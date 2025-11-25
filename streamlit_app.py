import streamlit as st
import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score
import plotly.express as px
import plotly.graph_objects as go
import io

st.set_page_config(page_title="Fibre Shape Factor Dashboard", layout="wide")

# --------------------- Helper functions ---------------------
@st.cache_data
def load_data(path):
    df = pd.read_csv(path).dropna(how="all")
    return df

@st.cache_data
def fit_power_model(x, y):
    mask = (x > 0) & (y > 0)
    x_pos = x[mask]
    y_pos = y[mask]
    if len(x_pos) < 2:
        return None
    logx = np.log(x_pos)
    logy = np.log(y_pos)
    b, loga = np.polyfit(logx, logy, 1)
    a = np.exp(loga)
    y_pred = a * x_pos ** b
    r2 = r2_score(y_pos, y_pred)
    return dict(a=float(a), b=float(b), r2=float(r2))

@st.cache_data
def fit_linear_model(x, y):
    if len(x) < 2:
        return None
    m, c = np.polyfit(x, y, 1)
    y_pred = m * x + c
    r2 = r2_score(y, y_pred)
    return dict(m=float(m), c=float(c), r2=float(r2))

@st.cache_data
def make_interpolators(shape_factor, df, particle_sizes):
    interpolators = {}
    for size in particle_sizes:
        col = f"Capture Efficiency percentage for {size}"
        if col not in df.columns:
            # create a flat extrapolator if missing
            interpolators[size] = lambda z, v=0.0: np.ones_like(z) * v
            continue
        y = df[col].values
        # need monotonic x for stable interp; sort
        idx = np.argsort(shape_factor)
        x_s = shape_factor[idx]
        y_s = y[idx]
        try:
            interpolators[size] = interp1d(x_s, y_s, kind='cubic', fill_value='extrapolate')
        except Exception:
            # fallback to linear
            interpolators[size] = interp1d(x_s, y_s, kind='linear', fill_value='extrapolate')
    return interpolators

# Inversion helpers for power and linear (safe when coefficients valid)
def invert_power(a, b, y):
    # solve x = (y/a)^(1/b)
    if a <= 0 or b == 0 or y <= 0:
        return np.nan
    return (y / a) ** (1.0 / b)

def invert_linear(m, c, y):
    if m == 0:
        return np.nan
    return (y - c) / m

# Generate blend matrix
@st.cache_data
def generate_blend_matrix(SDG, STr, SCirc, a_eff, b_eff, m_pd, c_pd, a_dhc, b_dhc, interpolators, particle_sizes, step=0.05):
    D_vals = np.arange(0, 1 + step, step)
    T_vals = np.arange(0, 1 + step, step)
    records = []
    for D in D_vals:
        for T in T_vals:
            C = 1 - D - T
            if C < -1e-9 or C > 1 + 1e-9:
                continue
            C = max(0.0, min(1.0, C))
            afsf = D * SDG + T * STr + C * SCirc
            # forward model
            eff = a_eff * (afsf ** b_eff) if (a_eff is not None) else np.nan
            pd_val = m_pd * afsf + c_pd if (m_pd is not None) else np.nan
            dhc = a_dhc * (afsf ** b_dhc) if (a_dhc is not None) else np.nan
            rec = {
                'Deep-grooved': float(D), 'Trilobal': float(T), 'Circular': float(C), 'AvgShape': float(afsf),
                'Efficiency': float(eff), 'Pressure drop': float(pd_val), 'Dust holding': float(dhc)
            }
            for s in particle_sizes:
                try:
                    rec[f'{s} capture'] = float(interpolators[s](afsf))
                except Exception:
                    rec[f'{s} capture'] = np.nan
            records.append(rec)
    return pd.DataFrame(records)

# --------------------- App UI ---------------------
st.title("Air Filter: Fibre Shape Factor — Streamlit Dashboard")
st.markdown(
    "This dashboard allows forward prediction (AFSF → properties), reverse recovery (targets → AFSF), and optimisation of fibre blends (Deep-grooved, Trilobal, Circular).\n\nUpload `Cleaned_Fibre_Data.csv` or use the default example if present in working directory."
)

# Sidebar: data upload & model fitting
st.sidebar.header("Data & Model Setup")
uploaded = st.sidebar.file_uploader("Upload Cleaned_Fibre_Data.csv", type=["csv"]) 
use_defaults = False
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded).dropna(how='all')
        st.sidebar.success("Data uploaded: {} rows".format(df.shape[0]))
    except Exception as e:
        st.sidebar.error("Failed to read uploaded CSV: {}".format(e))
        st.stop()
else:
    try:
        df = load_data("Cleaned_Fibre_Data.csv")
        st.sidebar.success("Loaded Cleaned_Fibre_Data.csv from working directory: {} rows".format(df.shape[0]))
    except Exception:
        st.sidebar.warning("No dataset found. The app will still run with default coefficients but interpolation and re-fitting will be disabled.")
        df = None
        use_defaults = True

# Default model coefficients (from your notebook) — editable
st.sidebar.markdown("**Model coefficients (editable)**")
col1, col2 = st.sidebar.columns(2)
with col1:
    a_eff = st.number_input('a_eff (efficiency)', value=98.48)
    b_eff = st.number_input('b_eff (efficiency)', value=0.00227, format="%.6f")
    a_dhc = st.number_input('a_dhc (DHC)', value=932.16)
    b_dhc = st.number_input('b_dhc (DHC)', value=-0.0747, format="%.6f")
with col2:
    m_pd = st.number_input('m_pd (pressure drop slope)', value=17.73)
    c_pd = st.number_input('c_pd (pressure drop intercept)', value=39.54)

st.sidebar.markdown("---")
st.sidebar.markdown("**Pure fibre shape factors (user-provided / defaults)**")
SDG = st.sidebar.number_input('S_deep_grooved', value=1.5, format="%.4f")
STr = st.sidebar.number_input('S_trilobal', value=0.14, format="%.4f")
SCirc = st.sidebar.number_input('S_circular', value=0.0, format="%.4f")

# Particle sizes
particle_sizes = ['1 μm', '3 μm', '5 μm', '10 μm']

# If df exists, compute interpolators and optionally re-fit models
if df is not None:
    shape_factor = df['Average fiber shape factor'].values
    interpolators = make_interpolators(shape_factor, df, particle_sizes)
    st.sidebar.success('Interpolators created for particle capture curves')
    # Option to re-fit models from data
    if st.sidebar.checkbox('Re-fit models from uploaded data'):
        try:
            # Fit efficiency
            if 'Final filtration efficiency' in df.columns:
                fit_eff = fit_power_model(df['Average fiber shape factor'].values, df['Final filtration efficiency'].values)
                if fit_eff:
                    a_eff = fit_eff['a']; b_eff = fit_eff['b']
                    st.sidebar.write(f"Refit efficiency: a={a_eff:.3f}, b={b_eff:.6f}, R2={fit_eff['r2']:.3f}")
            # Fit DHC
            if 'Dust holding capacity' in df.columns:
                fit_dhc = fit_power_model(df['Average fiber shape factor'].values, df['Dust holding capacity'].values)
                if fit_dhc:
                    a_dhc = fit_dhc['a']; b_dhc = fit_dhc['b']
                    st.sidebar.write(f"Refit DHC: a={a_dhc:.3f}, b={b_dhc:.6f}, R2={fit_dhc['r2']:.3f}")
            # Fit pressure drop
            if 'Initial Pressure drop' in df.columns:
                fit_pd = fit_linear_model(df['Average fiber shape factor'].values, df['Initial Pressure drop'].values)
                if fit_pd:
                    m_pd = fit_pd['m']; c_pd = fit_pd['c']
                    st.sidebar.write(f"Refit PD: m={m_pd:.3f}, c={c_pd:.3f}, R2={fit_pd['r2']:.3f}")
        except Exception as e:
            st.sidebar.error(f"Refit failed: {e}")
else:
    # create dummy interpolators that return NaN
    interpolators = {s: (lambda z, v=np.nan: np.ones_like(z) * v) for s in particle_sizes}

st.sidebar.markdown("---")

# --------------------- Main panels ---------------------
colA, colB = st.columns([1, 1])

with colA:
    st.header("Reverse Prediction: Targets → Recovered AFSF")
    st.markdown("Input target properties (you can leave some blank). The app will compute a recovered Average Fibre Shape Factor (AFSF) by inverting models and combining results using weights.")
    # Inputs
    tgt_eff = st.number_input('Target Efficiency (%)', min_value=0.0, max_value=100.0, value=97.5)
    tgt_pd = st.number_input('Target Pressure drop', min_value=0.0, value=52.0)
    tgt_dhc = st.number_input('Target Dust holding capacity', min_value=0.0, value=1000.0)
    tgt_1 = st.number_input('Target 1 μm capture (%)', min_value=0.0, value=23.0)
    tgt_3 = st.number_input('Target 3 μm capture (%)', min_value=0.0, value=29.0)

    st.markdown('**Property weights** (higher → more important)')
    w_eff = st.slider('Efficiency weight', 0.0, 5.0, 1.0)
    w_pd = st.slider('Pressure drop weight', 0.0, 5.0, 2.0)
    w_dhc = st.slider('Dust holding weight', 0.0, 5.0, 1.0)
    w_1 = st.slider('1 μm capture weight', 0.0, 5.0, 1.0)
    w_3 = st.slider('3 μm capture weight', 0.0, 5.0, 2.0)

    # Invert each property to recover AFSF
    recovered = {}
    methods_used = {}
    try:
        recovered['Efficiency'] = invert_power(a_eff, b_eff, tgt_eff) if (a_eff is not None) else np.nan
        methods_used['Efficiency'] = 'power'
    except Exception:
        recovered['Efficiency'] = np.nan
    try:
        recovered['Pressure drop'] = invert_linear(m_pd, c_pd, tgt_pd) if (m_pd is not None) else np.nan
        methods_used['Pressure drop'] = 'linear'
    except Exception:
        recovered['Pressure drop'] = np.nan
    try:
        recovered['Dust holding'] = invert_power(a_dhc, b_dhc, tgt_dhc) if (a_dhc is not None) else np.nan
        methods_used['Dust holding'] = 'power'
    except Exception:
        recovered['Dust holding'] = np.nan
    try:
        recovered['1 μm'] = float(interpolators['1 μm'].ravel()[0]) if False else np.nan
        # For particle capture we can't invert reliably without monotonic guarantee; approximate using root finding
        # We'll try a simple bracket search over plausible AFSF [min,max]
        af_min, af_max = 0.0, max(2.0, SDG, STr, SCirc)
        try:
            # brute-force search
            xs = np.linspace(af_min, af_max, 500)
            ys = interpolators['1 μm'](xs)
            ix = np.argmin(np.abs(ys - tgt_1))
            recovered['1 μm'] = float(xs[ix])
            methods_used['1 μm'] = 'interp-bruteforce'
        except Exception:
            recovered['1 μm'] = np.nan
    except Exception:
        recovered['1 μm'] = np.nan
    try:
        xs = np.linspace(af_min, af_max, 500)
        ys = interpolators['3 μm'](xs)
        ix = np.argmin(np.abs(ys - tgt_3))
        recovered['3 μm'] = float(xs[ix])
        methods_used['3 μm'] = 'interp-bruteforce'
    except Exception:
        recovered['3 μm'] = np.nan

    # Combine recovered AFSFs with weights
    wgts = {
        'Efficiency': w_eff,
        'Pressure drop': w_pd,
        'Dust holding': w_dhc,
        '1 μm': w_1,
        '3 μm': w_3
    }
    num = 0.0; den = 0.0
    for k, v in recovered.items():
        if np.isfinite(v) and wgts.get(k, 0) > 0:
            num += v * wgts[k]
            den += wgts[k]
    recovered_afsf = float(num / den) if den > 0 else np.nan

    st.metric('Recovered AFSF (weighted)', f"{recovered_afsf:.4f}" if np.isfinite(recovered_afsf) else 'N/A')
    st.write('Recovered individual AFSF estimates:')
    st.json(recovered)

with colB:
    st.header('Forward Prediction: AFSF → Properties')
    afsf_slider = st.slider('Set AFSF (Average fibre shape factor)', min_value=0.0, max_value= max(2.0, SDG, STr, SCirc), value=(recovered_afsf if np.isfinite(recovered_afsf) else 0.6), step=0.001)
    st.write('Using coefficients:')
    st.write({'a_eff': a_eff, 'b_eff': b_eff, 'm_pd': m_pd, 'c_pd': c_pd, 'a_dhc': a_dhc, 'b_dhc': b_dhc})

    pred_eff = a_eff * afsf_slider ** b_eff if (a_eff is not None) else np.nan
    pred_pd = m_pd * afsf_slider + c_pd if (m_pd is not None) else np.nan
    pred_dhc = a_dhc * afsf_slider ** b_dhc if (a_dhc is not None) else np.nan
    pred_1 = interpolators['1 μm'](afsf_slider) if callable(interpolators['1 μm']) else np.nan
    pred_3 = interpolators['3 μm'](afsf_slider) if callable(interpolators['3 μm']) else np.nan

    st.metric('Predicted Efficiency (%)', f"{pred_eff:.2f}")
    st.metric('Predicted Pressure drop', f"{pred_pd:.2f}")
    st.metric('Predicted Dust holding', f"{pred_dhc:.2f}")
    st.metric('Predicted 1 μm capture (%)', f"{float(pred_1):.2f}" if np.isfinite(pred_1) else 'N/A')
    st.metric('Predicted 3 μm capture (%)', f"{float(pred_3):.2f}" if np.isfinite(pred_3) else 'N/A')

# --------------------- Blend generation & optimisation ---------------------
st.markdown('---')
st.header('Blend Matrix Generation & Optimisation')
col1, col2 = st.columns([1,2])
with col1:
    st.markdown('**Grid & optimisation controls**')
    step = st.number_input('Grid step (fraction)', min_value=0.01, max_value=0.5, value=0.05, step=0.01)
    top_k = st.number_input('Show top K blends', min_value=1, max_value=50, value=10)
    optimize_btn = st.button('Generate & Optimise blends')
with col2:
    st.markdown('**Targets & weights used for scoring**')
    targets = {
        'Efficiency': tgt_eff,
        'Pressure drop': tgt_pd,
        'Dust holding': tgt_dhc,
        '1 μm capture': tgt_1,
        '3 μm capture': tgt_3
    }
    weights = {'Efficiency': w_eff, 'Pressure drop': w_pd, 'Dust holding': w_dhc, '1 μm capture': w_1, '3 μm capture': w_3}
    st.json(dict(targets=targets, weights=weights))

if optimize_btn:
    with st.spinner('Generating blends — this may take a few seconds...'):
        matrix_df = generate_blend_matrix(SDG, STr, SCirc, a_eff, b_eff, m_pd, c_pd, a_dhc, b_dhc, interpolators, particle_sizes, step)
        # compute score
        def compute_score(row):
            s = 0.0
            # Efficiency
            s += weights['Efficiency'] * abs(row['Efficiency'] - targets['Efficiency'])
            s += weights['Pressure drop'] * abs(row['Pressure drop'] - targets['Pressure drop'])
            s += weights['Dust holding'] * abs(row['Dust holding'] - targets['Dust holding'])
            s += weights['1 μm capture'] * abs(row['1 μm capture'] - targets['1 μm capture'])
            s += weights['3 μm capture'] * abs(row['3 μm capture'] - targets['3 μm capture'])
            return s
        matrix_df = matrix_df.dropna(subset=['AvgShape'])
        matrix_df['score'] = matrix_df.apply(compute_score, axis=1)
        matrix_df_sorted = matrix_df.sort_values('score').reset_index(drop=True)

    st.success('Blend generation complete')
    st.subheader(f'Top {top_k} blends (lowest weighted error)')
    st.dataframe(matrix_df_sorted.head(top_k).round(4))

    # Download
    csv_buf = matrix_df_sorted.to_csv(index=False).encode('utf-8')
    st.download_button('Download full blend matrix (CSV)', data=csv_buf, file_name='blend_matrix.csv', mime='text/csv')

    # Interactive plot: AvgShape vs score
    fig = px.scatter(matrix_df_sorted, x='AvgShape', y='score', hover_data=['Deep-grooved','Trilobal','Circular','Efficiency','Pressure drop'])
    st.plotly_chart(fig, use_container_width=True)

    # Show full table optionally
    if st.checkbox('Show full blend matrix (first 200 rows)'):
        st.dataframe(matrix_df_sorted.head(200))

# --------------------- Mass calculation ---------------------
st.markdown('---')
st.header('Mass per fibre type (g/m²)')
with st.form('mass_form'):
    bweight = st.number_input('Basis weight (g/m²)', min_value=50, max_value=2000, value=300)
    D_in = st.number_input('Deep-grooved fraction', min_value=0.0, max_value=1.0, value=0.45, step=0.01)
    T_in = st.number_input('Trilobal fraction', min_value=0.0, max_value=1.0, value=0.35, step=0.01)
    C_in = 1 - D_in - T_in
    st.write(f'Circular fraction (derived) = {C_in:.3f}')
    submitted = st.form_submit_button('Compute grams per m²')
    if submitted:
        def fiber_grams_per_m2(composition, basis_weight=300):
            grams = {ftype: frac * basis_weight for ftype, frac in composition.items()}
            percentages = {ftype: frac * 100 for ftype, frac in composition.items()}
            return grams, percentages
        comp = {'Deep-grooved': D_in, 'Trilobal': T_in, 'Circular': C_in}
        grams, pct = fiber_grams_per_m2(comp, basis_weight=bweight)
        st.write('== Results ==')
        st.write({k: f"{v:.2f} g/m² ({pct[k]:.2f}%)" for k, v in grams.items()})

st.markdown('---')
st.subheader('Notes & Next steps')
st.write('• You can upload your own `Cleaned_Fibre_Data.csv` with columns matching the code (Average fiber shape factor, Final filtration efficiency, Dust holding capacity, Initial Pressure drop, Capture Efficiency percentage for 1 μm, etc.).')
st.write('• Use small grid step for higher resolution (but slower).')
st.write('• I can export this app into a single-file Docker + Streamlit example if required.')

# End of app
