"""Workshop AstroBioLusitanos: visualizador de espetros de exoplanetas.

Correr com:  streamlit run app.py
"""

import base64
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = Path(__file__).parent / "data"

TELESCOPES = {
    "HST": "Telescópio Espacial Hubble",
    "ELT": "Extremely Large Telescope",
    "JWST": "Telescópio Espacial James Webb",
}

PLANETS = ["Geras b", "Glaucus c", "Krypton b", "Medea c", "Minerva b"]

# Códigos de acesso: um por observação (planeta + telescópio).
# Regra: posição no alfabeto das 3 primeiras letras do planeta + código do
# telescópio (HST 11, ELT 22, JWST 33). Ex.: Glaucus c, HST -> 7 12 1 11 -> 712111
CODES = {
    "751811": ("Geras b", "HST"),     "751822": ("Geras b", "ELT"),     "751833": ("Geras b", "JWST"),
    "712111": ("Glaucus c", "HST"),   "712122": ("Glaucus c", "ELT"),   "712133": ("Glaucus c", "JWST"),
    "11182511": ("Krypton b", "HST"), "11182522": ("Krypton b", "ELT"), "11182533": ("Krypton b", "JWST"),
    "135411": ("Medea c", "HST"),     "135422": ("Medea c", "ELT"),     "135433": ("Medea c", "JWST"),
    "1391411": ("Minerva b", "HST"),  "1391422": ("Minerva b", "ELT"),  "1391433": ("Minerva b", "JWST"),
}

# Código geral: desbloqueia todas as observações. "batota" -> b2 a1 t20 o15 t20 a1
MASTER_CODE = "212015201"

# Todas as moléculas mostradas para cada planeta (ordem dos painéis).
# O N2 dos ficheiros do PSG não é mostrado: não tem bandas nesta gama.
MOLECULES = ["H2O", "CO2", "O2", "O3", "CH4", "NH3", "NO", "H2", "He"]

# Abundâncias (títulos dos PNG em "Molecular spectra").
ABUNDANCES = {
    "Geras b": {"H2O": "1", "CO2": "0,03", "O2": "25", "O3": "0,000006"},
    "Glaucus c": {"CH4": "25", "NH3": "0,00001", "NO": "0,00001"},
    "Krypton b": {"CH4": "0,001", "CO2": "0,05", "H2O": "0,5"},
    "Medea c": {"H2O": "0,01", "CO2": "5", "NO": "0,0001"},
    "Minerva b": {"H2": "84", "He": "14", "CO2": "1", "CH4": "1", "H2O": "0,1"},
}

# Moléculas "isco" (ausentes no planeta): o espetro vem deste planeta,
# com o mesmo telescópio.
DECOY_SOURCE = {
    "H2O": "Geras b", "CO2": "Geras b", "O2": "Geras b", "O3": "Geras b",
    "CH4": "Krypton b", "NH3": "Glaucus c", "NO": "Medea c",
    "H2": "Minerva b", "He": "Minerva b",
}

MOLECULE_COLOURS = {
    "H2O": "#3FA7D6",
    "CO2": "#E4572E",
    "O3": "#8E44AD",
    "O2": "#27AE60",
    "CH4": "#F39C12",
    "NH3": "#16A085",
    "NO": "#D81B60",
    "H2": "#6D4C41",
    "He": "#B7950B",
}

TOTAL_COLOUR = "#0000FF"
AXIS_TITLE_SIZE = 18
TICK_SIZE = 15
PANEL_TITLE_SIZE = 18
SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def pretty(molecule: str) -> str:
    """H2O -> H₂O"""
    return molecule.translate(SUBSCRIPTS)


@st.cache_data
def load_spectrum(planet: str, telescope: str) -> pd.DataFrame:
    """Lê um ficheiro de transmitância do PSG (comprimento de onda em µm)."""
    path = DATA_DIR / f"{planet.replace(' ', '_')}_{telescope}.txt"
    header = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("# Wave"):
                header = line.lstrip("#").split()
                break
    if header is None:
        raise ValueError(f"Cabeçalho de colunas não encontrado em {path.name}")
    header[0] = "wavelength"
    return pd.read_csv(path, comment="#", sep=r"\s+", header=None, names=header)


# Cada espetro molecular é identificado por "molécula@planeta de origem".
def spectrum_id(mol: str, source: str) -> str:
    return f"{mol}@{source}"


def parse_id(sid: str) -> tuple[str, str]:
    mol, source = sid.split("@")
    return mol, source


def spectrum_label(sid: str) -> str:
    mol, source = parse_id(sid)
    return f"{pretty(mol)} {ABUNDANCES[source][mol]}%"


def abundance_value(sid: str) -> float:
    mol, source = parse_id(sid)
    return float(ABUNDANCES[source][mol].replace(",", "."))


# Tolerâncias para considerar duas bandas "iguais" (curvas praticamente planas)
AREA_TOL = 1e-4   # µm
DEPTH_TOL = 1e-3


@st.cache_data
def band_strength(sid: str, telescope: str) -> tuple[float, float]:
    """Área da absorção, integral de (1 - T) dλ, e profundidade máxima, max(1 - T)."""
    mol, source = parse_id(sid)
    df = load_spectrum(source, telescope)
    absorption = 1.0 - df[mol].to_numpy()
    return float(np.trapezoid(absorption, df["wavelength"])), float(absorption.max())


def is_ordered(ids: list[str], telescope: str) -> bool:
    """Ids por ordem decrescente de abundância: a banda nunca pode ficar mais forte."""
    strengths = [band_strength(sid, telescope) for sid in ids]
    return all(
        a_lo <= a_hi + AREA_TOL and d_lo <= d_hi + DEPTH_TOL
        for (a_hi, d_hi), (a_lo, d_lo) in zip(strengths, strengths[1:])
    )


@st.cache_data
def hard_mode_variants(planet: str, mol: str, telescope: str) -> list[str]:
    """Versões da molécula (abundâncias de todos os planetas) para o modo difícil.

    Os espetros vêm de modelos de atmosferas diferentes (pressão, temperatura,
    peso molecular), por isso uma abundância menor pode dar uma banda mais
    forte. Escolhe-se o maior subconjunto em que a banda (área e profundidade)
    nunca aumenta quando a abundância diminui, incluindo sempre o espetro
    mostrado no modo normal. Em caso de empate, fica o subconjunto em que as
    versões consecutivas são mais fáceis de distinguir.
    """
    anchor = normal_spectrum(planet, mol)
    ids = sorted(
        (spectrum_id(mol, p) for p in PLANETS if mol in ABUNDANCES[p]),
        key=abundance_value, reverse=True,
    )

    def separation(subset: tuple[str, ...]) -> float:
        areas = [band_strength(sid, telescope)[0] for sid in subset]
        if len(areas) < 2:
            return 0.0
        return min((hi + 1e-6) / (lo + 1e-6) for hi, lo in zip(areas, areas[1:]))

    for size in range(len(ids), 0, -1):
        candidates = [
            c for c in combinations(ids, size)
            if anchor in c and is_ordered(list(c), telescope)
        ]
        if candidates:
            return list(max(candidates, key=separation))
    return [anchor]


def normal_spectrum(planet: str, mol: str) -> str:
    """O espetro do planeta, ou um isco de outro planeta se a molécula não existir."""
    return spectrum_id(mol, planet if mol in ABUNDANCES[planet] else DECOY_SOURCE[mol])


def spectra_for(planet: str, mol: str, telescope: str, hard: bool) -> list[str]:
    """Espetros mostrados quando se escolhe uma molécula."""
    if not hard:
        return [normal_spectrum(planet, mol)]
    return hard_mode_variants(planet, mol, telescope)


def molecule_spectra(planet: str, telescope: str, ids: list[str]) -> pd.DataFrame:
    """Espetro total do planeta + os espetros moleculares pedidos (uma coluna por id)."""
    df = load_spectrum(planet, telescope)[["wavelength", "Total"]].copy()
    for sid in ids:
        mol, source = parse_id(sid)
        df[sid] = load_spectrum(source, telescope)[mol].to_numpy()
    return df


def build_figure(df: pd.DataFrame, spectra: list[str], overlay_total: bool) -> go.Figure:
    """Painel do espetro total em cima e um painel por molécula por baixo.

    Todos os painéis partilham o mesmo eixo x: fazer zoom num deles
    faz zoom em todos, e o cursor mostra o mesmo comprimento de onda
    em todos os painéis.
    """
    n = 1 + len(spectra)
    total_h, mol_h, gap = 1.6, 1.0, 0.25  # alturas relativas
    heights = [total_h] + [mol_h] * len(spectra)
    span = sum(heights) + gap * (n - 1)

    # Todos os painéis usam a escala vertical do espetro total, para que a
    # profundidade das bandas seja comparável e variações ínfimas (p. ex.
    # 0.999995 -> 0.999999) não pareçam bandas reais.
    ymin = float(df[["Total", *spectra]].min().min())
    pad = 0.05 * (1.0 - ymin) + 0.002
    y_range = [ymin - pad, 1.0 + pad]

    fig = go.Figure()
    top = 1.0
    for i, h in enumerate(heights):
        bottom = top - h / span
        axis = "yaxis" if i == 0 else f"yaxis{i + 1}"
        fig.layout[axis] = dict(
            domain=[max(bottom, 0), top],
            title=dict(text="Transmitância" if i == 0 else "", font=dict(size=AXIS_TITLE_SIZE)),
            gridcolor="#DDDDDD",
            griddash="dash",
            zeroline=False,
            showline=True,
            linecolor="#444444",
            range=y_range,
            tickfont=dict(size=TICK_SIZE),
        )
        top = bottom - gap / span

    def yref(i: int) -> str:
        return "y" if i == 0 else f"y{i + 1}"

    def title(i: int, text: str, colour: str) -> None:
        domain_top = fig.layout["yaxis" if i == 0 else f"yaxis{i + 1}"].domain[1]
        fig.add_annotation(
            text=f"<b>{text}</b>", x=0.5, y=domain_top, xref="paper", yref="paper",
            xanchor="center", yanchor="bottom", showarrow=False,
            font=dict(size=PANEL_TITLE_SIZE, color=colour),
        )

    x = df["wavelength"]
    fig.add_trace(go.Scatter(
        x=x, y=df["Total"], name="Total", line=dict(color=TOTAL_COLOUR, width=3),
        xaxis="x", yaxis=yref(0), hoverinfo="none",
    ))
    title(0, "Espetro do planeta", TOTAL_COLOUR)

    for i, sid in enumerate(spectra, start=1):
        mol, _ = parse_id(sid)
        colour = MOLECULE_COLOURS.get(mol, "#555555")
        if overlay_total:
            fig.add_trace(go.Scatter(
                x=x, y=df["Total"], name="Total", showlegend=False,
                line=dict(color=TOTAL_COLOUR, width=1.5, dash="dot"),
                opacity=0.5, hoverinfo="skip", xaxis="x", yaxis=yref(i),
            ))
        fig.add_trace(go.Scatter(
            x=x, y=df[sid], name=spectrum_label(sid), line=dict(color=colour, width=3),
            xaxis="x", yaxis=yref(i), hoverinfo="none",
        ))
        title(i, spectrum_label(sid), colour)

    fig.update_layout(
        xaxis=dict(
            title=dict(text="Comprimento de onda (µm)", font=dict(size=AXIS_TITLE_SIZE)),
            anchor=yref(n - 1),
            range=[x.min(), x.max()],
            gridcolor="#DDDDDD",
            griddash="dash",
            showline=True,
            linecolor="#444444",
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            spikethickness=1.5,
            spikedash="solid",
            spikecolor="#555555",
            tickfont=dict(size=TICK_SIZE),
        ),
        height=int(170 * span),
        margin=dict(l=80, r=20, t=35, b=65),
        showlegend=False,
        # Sem caixa de valores: só a linha vertical no comprimento de onda do cursor
        hovermode="x",
        hoversubplots="axis",
        template="plotly_white",
        dragmode="zoom",
        separators=", ",  # vírgula decimal
    )
    return fig


# ---------------------------------------------------------------- página
st.set_page_config(page_title="Atmosferas de exoplanetas", page_icon="🔭", layout="wide")

# Botões passam para a linha seguinte em ecrãs estreitos (telemóveis)
st.markdown(
    "<style>[data-testid='stButtonGroup'] div {flex-wrap: wrap;}</style>",
    unsafe_allow_html=True,
)

logo_b64 = base64.b64encode((Path(__file__).parent / "logo.png").read_bytes()).decode()
st.markdown(
    f"""<div style="display:flex; align-items:center; gap:0.8rem; margin-bottom:0.5rem">
    <img src="data:image/png;base64,{logo_b64}" style="height:clamp(56px, 12vw, 90px)">
    <span style="font-size:clamp(1.5rem, 6vw, 2.6rem); font-weight:700; line-height:1.15">
    🔭 Atmosferas de exoplanetas</span></div>""",
    unsafe_allow_html=True,
)

def keep_selection(key: str) -> None:
    """Clicar na opção já escolhida não a desmarca (a página não fica vazia)."""
    last = f"_last_{key}"
    if st.session_state[key] is None:
        st.session_state[key] = st.session_state.get(last)
    else:
        st.session_state[last] = st.session_state[key]


for _key, _default in (("telescope", "HST"), ("planet", PLANETS[0])):
    st.session_state.setdefault(_key, _default)
    st.session_state.setdefault(f"_last_{_key}", _default)
st.session_state.setdefault("unlocked", set())  # observações desbloqueadas nesta sessão


def is_unlocked(planet: str, telescope: str) -> bool:
    return (planet, telescope) in st.session_state.unlocked


def try_code() -> None:
    """Desbloqueia a observação do código introduzido e mostra-a."""
    code = st.session_state.code.strip()
    st.session_state.code = ""
    st.session_state.code_error = code not in CODES and code != MASTER_CODE
    if code == MASTER_CODE:
        st.session_state.unlocked |= set(CODES.values())
    elif code in CODES:
        planet, telescope = CODES[code]
        st.session_state.unlocked.add((planet, telescope))
        for key, value in (("planet", planet), ("telescope", telescope)):
            st.session_state[key] = value
            st.session_state[f"_last_{key}"] = value

col_tel, col_planet = st.columns([1, 2])
with col_tel:
    telescope = st.segmented_control(
        "Telescópio", options=list(TELESCOPES), key="telescope",
        on_change=keep_selection, args=("telescope",),
        format_func=lambda t: t if is_unlocked(st.session_state.planet, t) else f"🔒 {t}",
        help=" · ".join(f"{k}: {v}" for k, v in TELESCOPES.items()),
    )
with col_planet:
    planet = st.pills(
        "Planeta", options=PLANETS, key="planet",
        on_change=keep_selection, args=("planet",),
        format_func=lambda p: p if any(is_unlocked(p, t) for t in TELESCOPES) else f"🔒 {p}",
    )

if not telescope or not planet:
    st.info("Escolhe um telescópio e um planeta.")
    st.stop()

if not is_unlocked(planet, telescope):
    with st.form("code_form", border=False):
        st.text_input(f"🔒 Código de acesso · {planet} ({telescope})", key="code", max_chars=10)
        st.form_submit_button("Desbloquear", on_click=try_code)
    if st.session_state.get("code_error"):
        st.error("Código errado.")
    st.stop()

col_mol, col_toggles = st.columns([3, 1], vertical_alignment="bottom")
with col_toggles:
    hard = st.toggle("Modo difícil", value=False, key="hard")
    overlay = st.toggle("Sobrepor espetro do planeta", value=False, key="overlay")

with col_mol:
    selected = st.pills(
        "Moléculas", options=MOLECULES, default=[], selection_mode="multi",
        format_func=pretty, key=f"mol_{planet}",
    )

st.caption(f"**{planet}** · {TELESCOPES[telescope]} ({telescope})")

spectra = [
    sid
    for mol in MOLECULES if mol in (selected or [])  # manter a ordem
    for sid in spectra_for(planet, mol, telescope, hard)
]
df = molecule_spectra(planet, telescope, spectra)
st.plotly_chart(
    build_figure(df, spectra, overlay),
    width="stretch",
    config={"displaylogo": False, "scrollZoom": False,
            "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"]},
)
st.caption("Arrasta para fazer zoom · duplo clique para voltar ao início")
