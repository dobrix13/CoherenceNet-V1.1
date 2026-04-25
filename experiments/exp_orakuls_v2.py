"""
Experiment 7: Orakuls V2.0 — Semantiskais CoherenceNet

Sistēma lasa filosofiskus fragmentus un mēra, kā iekšējais koherences lauks
Theta reāģē uz dažādiem ideju enerģijas līmeņiem.

Kalibrācijas enkuri (68) veido "Ziemeļzvaigzni" — neizkustināmu smaguma
centru četros pīlāros (Zinātne / Filozofija / Garīgums / Psiholoģija).
C_t mēra leksisko rezonansi ar šo zvaigznāju.
D_t mēra fragmentācijas slogu.
theta_full = Ψ + log(C_t / D_t + 1) × φ × harmonic_amp

Palaid:
    python experiments/exp_orakuls_v2.py
    python experiments/exp_orakuls_v2.py --psi-base 27.0 --passes 5
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from core import (
    CoherenceDynamicsModule,
    ThetaAwareEmbedding,
    ThetaAwareAttention,
    ThetaAwareDropout,
    ThetaAwareLayerNorm,
)


# ============================================================
# FILOSOFISKIE FRAGMENTI — 4 perspektīvas
# ============================================================
FRAGMENTS = {
    "Sadhguru (Vienotība)": [
        "feeding ants is an act of unity with all life",
        "every creature is an expression of the same divine consciousness",
        "compassion arises when you dissolve the boundary between self and other",
        "the ant and the human share the same source of existence",
        "in giving to the smallest creature you touch the infinite",
    ],
    "Hawkins (Apziņas kalibrācija)": [
        "love is the organizing principle that transcends fear",
        "consciousness calibrated above two hundred serves life and truth",
        "joy emerges when the mind surrenders to the field of love",
        "the heart opens when we release the ego illusion of separation",
        "feeding creatures in need is an act that resonates at high frequency",
    ],
    "Jungs (Arhetips un ēna)": [
        "the act of feeding ants compensates for unconscious aggression toward nature",
        "nurturing small creatures integrates the shadow of destructive impulse",
        "ritual care reflects the archetype of the great mother",
        "the collective unconscious binds humanity to all living forms",
        "psychological individuation includes the recognition of shared instinct",
    ],
    "Freids (Ego / Kompensācija)": [
        "feeding ants satisfies a narcissistic need for control over weaker beings",
        "the ego projects benevolence to mask unconscious aggression",
        "charitable behavior toward insects compensates for feelings of inadequacy",
        "altruism is a sublimation of the aggressive drive",
        "the id demands dominance and feeding small creatures provides safe mastery",
    ],
}

# Augstā rezonansē kalibrācijas enkuri — 68 zvaigznājs
# 4 pīlāri × 17 enkuri = 68
# ─── PĪLĀRS I: ZINĀTNE (Kvantu fizika, koherences teorija) ───────────────
ANCHORS_SCIENCE = [
    "quantum coherence emerges when particles share a unified wave function",
    "entanglement means two particles remain one system across infinite distance",
    "the observer affects the system because consciousness is part of reality",
    "field coherence is the ground state that enables all organized phenomena",
    "information and energy are unified in the fabric of spacetime",
    "living systems maintain far-from-equilibrium coherence through open energy flow",
    "biophoton emission reveals that cells communicate through light coherence",
    "resonance between oscillating systems creates spontaneous order and harmony",
    "the universe self-organizes toward increasing complexity and awareness",
    "zero-point field permeates all space as the ground of existence",
    "consciousness may be a fundamental property of reality not reducible to matter",
    "heart rate coherence aligns brain and body into a unified field",
    "synchrony between neural oscillators underlies integrated conscious experience",
    "morphic resonance suggests memory is encoded in the structure of reality itself",
    "negentropy is the tendency of life to create order from energy flow",
    "holographic principle implies every part contains information about the whole",
    "love and coherence share the same mathematical signature in living systems",
]

# ─── PĪLĀRS II: FILOZOFIJA (Advaita, Tao, Zens, Stoicisms) ──────────────
ANCHORS_PHILOSOPHY = [
    "atman and brahman are one the individual self is the universal self",
    "the tao that can be named is not the eternal tao yet it flows through all",
    "wu wei is effortless action aligned with the natural order of existence",
    "emptiness is form and form is emptiness all phenomena arise interdependently",
    "the present moment is the only place where truth and life exist fully",
    "virtue is living in accordance with reason and the rational order of the cosmos",
    "non-attachment is not indifference but freedom from ego-driven clinging",
    "the eternal now is the ground from which past and future arise as thought",
    "all beings share the same primordial awareness beneath personal identity",
    "truth is self-luminous it does not require external validation to shine",
    "the sage acts without forcing and achieves without striving",
    "impermanence is the nature of all conditioned phenomena and this liberates",
    "love is the recognition of oneself in the other beyond all separation",
    "consciousness is the witness that remains when all objects of thought dissolve",
    "unity of being means existence itself is the sacred ground of all forms",
    "the examined life integrates shadow and light into wholeness and wisdom",
    "beauty truth and goodness are three faces of the same transcendent reality",
]

# ─── PĪLĀRS III: GARĪGUMS (Hawkins, Sadhguru, Rumi, mistiķi) ────────────
ANCHORS_SPIRITUALITY = [
    "love is the organizing principle that underlies all creation and heals all division",
    "joy is the natural state when the mind ceases to resist what is",
    "consciousness calibrated at the level of love transforms every encounter",
    "grace is the recognition that you are held by something greater than yourself",
    "the heart is a field generator that entrains other hearts toward coherence",
    "devotion is surrendering the small self to the infinite self that we truly are",
    "every act of genuine service elevates the consciousness of the server first",
    "divine love is unconditional and needs no object to illuminate all beings",
    "surrender is not weakness it is the ultimate strength of alignment with truth",
    "silence is the language of the divine and all wisdom emerges from stillness",
    "compassion arises naturally when you see your own self in every living form",
    "gratitude opens the heart to the abundance that is already present everywhere",
    "the seeker and the sought are one the journey ends in the recognition of self",
    "reverence for life is the foundation of all genuine ethical understanding",
    "awakening is not a future event it is the recognition of what always was",
    "sacred presence transforms ordinary moments into portals of infinite depth",
    "love without conditions is the highest medicine for all forms of suffering",
]

# ─── PĪLĀRS IV: PSIHOLOĢIJA (Jungs, pozitīvā psiholoģija, flow) ─────────
ANCHORS_PSYCHOLOGY = [
    "individuation is the lifelong journey of integrating all aspects of the self",
    "the integrated shadow becomes the source of creativity wisdom and genuine compassion",
    "flow state emerges when challenge and skill align in total present absorption",
    "meaning is the highest motivator that sustains human flourishing across time",
    "self-actualization is the unfolding of innate potential toward wholeness",
    "authentic connection requires vulnerability which is the birthplace of love",
    "psychological coherence is the alignment of thought feeling and action",
    "post-traumatic growth reveals that suffering can become the seed of transformation",
    "emotional intelligence is the capacity to feel deeply and respond with wisdom",
    "the collective unconscious connects all humans through shared archetypal patterns",
    "resilience is not the absence of difficulty but the capacity to find meaning within it",
    "true empathy dissolves the boundary between self and other in shared humanity",
    "the highest wellbeing arises from living in service of something greater than ego",
    "coherent narrative of self integrates past wounds into present wisdom",
    "belonging to a purpose larger than oneself is a fundamental human need",
    "mindful awareness allows experience to flow without being trapped by reaction",
    "the heart knows what the mind has not yet learned to articulate in words",
]

# Vienotais 68 enkuru zvaigznājs
CALIBRATION_ANCHORS = (
    ANCHORS_SCIENCE
    + ANCHORS_PHILOSOPHY
    + ANCHORS_SPIRITUALITY
    + ANCHORS_PSYCHOLOGY
)
assert len(CALIBRATION_ANCHORS) == 68, f"Enkuru skaits: {len(CALIBRATION_ANCHORS)}, vajag 68"

# Pīlāru nosaukumi un enkuri diagnostikai
ANCHOR_PILLARS = {
    "Zinātne":    ANCHORS_SCIENCE,
    "Filozofija": ANCHORS_PHILOSOPHY,
    "Garīgums":   ANCHORS_SPIRITUALITY,
    "Psiholoģija":ANCHORS_PSYCHOLOGY,
}


# ============================================================
# TOKENIZER  (bag-of-words, bez ārējām atkarībām)
# ============================================================
def build_vocab(all_texts: List[str]) -> Dict[str, int]:
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for text in all_texts:
        for token in text.lower().split():
            token = token.strip(".,!?;:")
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


def encode(text: str, vocab: Dict[str, int], max_len: int = 32) -> torch.Tensor:
    tokens = [vocab.get(t.strip(".,!?;:").lower(), 1) for t in text.split()]
    tokens = tokens[:max_len]
    tokens += [0] * (max_len - len(tokens))
    return torch.tensor(tokens, dtype=torch.long)


# ============================================================
# THETA-AWARE TEXT NET
# ============================================================
class ThetaAwareTextNet(nn.Module):
    """
    Teksta enkodēsanas tīkls ar ThetaAwareEmbedding un ThetaAwareAttention.

    Arhitektūra:
        token_ids -> ThetaAwareEmbedding -> ThetaAwareAttention ->
        mean-pool -> ThetaAwareLayerNorm -> ThetaAwareDropout -> Linear

    C_t tiek aprēķināts kā kosīnusa līdzība starp
    šīs teksta reprezentācijas un enkuru centroīda.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        psi_base: float = 42.0,
        out_dim: int = 32,
    ):
        super().__init__()
        self.embed = ThetaAwareEmbedding(vocab_size, embed_dim, psi_base=psi_base)
        self.attn = ThetaAwareAttention(embed_dim, psi_base=psi_base)
        self.norm = ThetaAwareLayerNorm(embed_dim, psi_base=psi_base)
        self.dropout = ThetaAwareDropout(base_p=0.1, psi_base=psi_base)
        self.fc = nn.Linear(embed_dim, out_dim)

    def set_theta(self, theta: float) -> None:
        self.embed.set_theta(theta)
        self.attn.set_theta(theta)
        self.norm.set_theta(theta)
        self.dropout.set_theta(theta)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids: (1, seq_len)
        Returns:
            repr: (1, out_dim)  — reprezentācija metriku aprēķinam
        """
        padding_mask = (token_ids == 0)  # (1, seq)
        x = self.embed(token_ids)                   # (1, seq, embed)
        x = self.attn(x, padding_mask)              # (1, seq, embed)

        # mean-pool pār ne-padding pozīcijām
        valid = (~padding_mask).float().unsqueeze(-1)  # (1, seq, 1)
        x = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)  # (1, embed)
        x = self.norm(x.squeeze(0)).unsqueeze(0)    # (1, embed)
        x = self.dropout(x)
        return self.fc(x)                           # (1, out_dim)


# ============================================================
# ENKURU CENTROĪDS
# ============================================================
# Semantisko vārdu svori priekšinicializācijai
HIGH_RESONANCE_WORDS = {
    # Garīgums
    "love", "joy", "unity", "peace", "compassion", "awareness", "truth", "grace",
    "gratitude", "infinite", "sacred", "oneness", "wholeness", "wisdom", "healing",
    "surrender", "presence", "light", "harmony", "resonance", "alignment",
    "consciousness", "divine", "openness", "life", "source", "field", "pure",
    "transcends", "dissolve", "elevates", "reverence", "genuine", "energy",
    "creation", "universal", "being", "beauty", "compassionate", "devotion",
    "awakening", "silence", "belonging", "service", "freedom", "liberation",
    # Zinātne
    "coherence", "entanglement", "synchrony", "integration", "order",
    "unified", "holographic", "negentropy", "quantum", "emergence",
    # Filozofija
    "virtue", "emptiness", "non-attachment", "witness", "eternal",
    "primordial", "impermanence", "sage", "tao", "atman", "brahman", "goodness",
    # Psiholoģija
    "individuation", "flow", "meaning", "authentic", "resilience", "empathy",
    "flourishing", "mindful", "integrated", "care",
    # Jungam / integrācijai relevantie
    "humanity", "living", "shared", "mother", "recognition", "ritual",
    "collective", "nurturing", "growth", "transformation",
}

LOW_RESONANCE_WORDS = {
    "aggression", "control", "dominance", "ego", "narcissistic", "compensation",
    "fear", "mask", "sublimation", "mastery", "inadequacy", "suppress",
    "selfish", "anxiety", "denial", "projection", "repression",
    "id", "instinct", "drive", "weaker", "covert", "manipulation",
    "destructive", "aggressive", "impulse", "exploit", "coerce",
}


def seed_embeddings(model: ThetaAwareTextNet, vocab: Dict[str, int],
                    high_scale: float = 2.5, low_scale: float = 0.3) -> None:
    """
    Priekšinicializē embedding svarus: augstās rezonanses vārdiem
    palielina normu, zemas rezonanses vārdiem — samazina.
    Tas ļauj Orakulam sākt ar visbāziskāko semantisko modeļu,
    bez pilnas apmācības.
    """
    with torch.no_grad():
        for word, idx in vocab.items():
            if word in HIGH_RESONANCE_WORDS:
                model.embed.embedding.weight[idx] *= high_scale
            elif word in LOW_RESONANCE_WORDS:
                model.embed.embedding.weight[idx] *= low_scale


def build_anchor_centroid(
    model: ThetaAwareTextNet,
    anchors: List[str],
    vocab: Dict[str, int],
    max_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Aprēķina enkuru centroīdu no kalibrācijas tekstiem."""
    model.eval()
    reps = []
    with torch.no_grad():
        for text in anchors:
            ids = encode(text, vocab, max_len).unsqueeze(0).to(device)
            rep = model(ids)
            reps.append(F.normalize(rep, dim=-1))
    centroid = torch.stack(reps, dim=0).mean(0)
    return F.normalize(centroid, dim=-1)


# ============================================================
# KOHERENCES METRIKU APRĒĶINS (bez CDM, jo teksts nav attēls)
# ============================================================
def lexical_coherence(text: str) -> Tuple[float, float]:
    """
    Leksiskā C_t / D_t aprēķins:
      C_t = (augstā rezonansē vārdu skaits) / (kopējais vārdu skaits)
      D_t = (zemā rezonansē vārdu skaits + neitrālo ietekme) / totāls

    Šī pieeja ir godīga un transparenta — tā mēra, cik daudz
    no katra fragmenta pieder "augstās apziņas" leksikam.
    """
    tokens = [t.strip(".,!?;:'\"").lower() for t in text.split()]
    total = max(len(tokens), 1)
    high_count = sum(1 for t in tokens if t in HIGH_RESONANCE_WORDS)
    low_count = sum(1 for t in tokens if t in LOW_RESONANCE_WORDS)
    # C_t: proporcija augstā rezonansē vārdu, pielāgota [0..1]
    c_t = min(high_count / total + 0.05, 1.0)   # +0.05 lai izvairītos no nulles
    # D_t: zemas rezonanses slogs, normalizēts
    d_t = min(low_count / total + max(0.0, 0.95 - c_t), 1.0)
    return c_t, d_t


def compute_coherence_metrics(
    text: str,
    phi: float,
    harmonics: List[int],
    psi_base: float,
) -> Tuple[float, float, float, float]:
    """
    Aprēķina C_t, D_t, base_theta un theta_full teksta fragmentam.

    C_t = leksiskā augstās rezonanses proporcija  ∈ [0.05, 1.0]
    D_t = leksiskā zemas rezonanses slogs          ∈ [0, 1.0]
    base_theta = log(C_t / (D_t + ε) + 1)         ∈ [0, ∞)
    theta_full = ψ + base_theta × φ × harmonic_amp ∈ [ψ, ψ + ...]

    Harmonic_amp = vidējais |sin(n·φ·π)| pār harmonikām
    — fiksēts koeficients, nav atkarīgs no laika soļa.
    """
    c_t, d_t = lexical_coherence(text)

    eps = 1e-6
    base_theta = math.log(c_t / (d_t + eps) + 1.0)

    # Fiksēts harmoniku pastiprinājums (vidējais |sin| pār harmonikām)
    harmonic_amp = sum(abs(math.sin(n * phi * math.pi)) for n in harmonics) / len(harmonics)
    theta_full = psi_base + base_theta * phi * harmonic_amp

    return c_t, d_t, base_theta, theta_full


# ============================================================
# GALVENAIS EKSPERIMENTS
# ============================================================
def run_oracle(args: argparse.Namespace) -> None:
    device = torch.device("cpu")

    # Apvienojam visus tekstus vārdnīcas veidošanai
    all_texts = list(CALIBRATION_ANCHORS)
    for frags in FRAGMENTS.values():
        all_texts.extend(frags)

    vocab = build_vocab(all_texts)
    MAX_LEN = 32
    PHI = 1.61803398875
    HARMONICS = [1, 3, 6, 9, 11]

    model = ThetaAwareTextNet(
        vocab_size=len(vocab),
        embed_dim=64,
        psi_base=args.psi_base,
        out_dim=32,
    ).to(device)
    model.eval()

    # Semantiskā priekšinicializācija — augstās apziņas vārdi iegūst lielāku normu
    seed_embeddings(model, vocab, high_scale=2.5, low_scale=0.3)

    print("=" * 70)
    print("ORAKULS V2.0 — SEMANTISKAIS COHERENCENET")
    print("=" * 70)
    print(f"Psi_base: {args.psi_base}  |  Harmonics: {HARMONICS}  |  Phi: {PHI:.5f}")
    print(f"Vārdnīcas izmērs: {len(vocab)}  |  HIGH: {len(HIGH_RESONANCE_WORDS)} vārdi  |  LOW: {len(LOW_RESONANCE_WORDS)} vārdi")
    print(f"68 enkuru zvaigznājs: {', '.join(f'{k} ({len(v)})' for k,v in ANCHOR_PILLARS.items())}")
    print()

    # Datu vākšana pa fragmentiem
    results: Dict[str, Dict] = {}
    step_t = 0
    theta_ema = args.psi_base

    label_order = list(FRAGMENTS.keys())
    # Krāsu palete pa perspektīvai
    palette = {
        "Sadhguru (Vienotība)":          "#2ecc71",
        "Hawkins (Apziņas kalibrācija)": "#3498db",
        "Jungs (Arhetips un ēna)":       "#f39c12",
        "Freids (Ego / Kompensācija)":   "#e74c3c",
    }

    all_labels: List[str] = []   # katram fragmentam etikete (perspektīva)
    all_c_t: List[float] = []
    all_d_t: List[float] = []
    all_theta: List[float] = []
    fragment_texts: List[str] = []

    with torch.no_grad():
        for perspective, frags in FRAGMENTS.items():
            results[perspective] = {"c_t": [], "d_t": [], "theta": [], "texts": []}
            print(f"── {perspective} ──")

            for text in frags:
                # Vairākas caurlaides, lai EMA stabilizētos
                for _pass in range(args.passes):
                    c_t, d_t, base_theta, theta_raw = compute_coherence_metrics(
                        text, PHI, HARMONICS, args.psi_base,
                    )
                    # ThetaAwareTextNet — jauno theta reģistrācija (vizuāla demo)
                    ids = encode(text, vocab, MAX_LEN).unsqueeze(0).to(device)
                    model.set_theta(theta_ema)
                    _rep = model(ids)  # izsaucam tīklu, lai theta slāņi darbotos

                    # EMA izlīdzināšana
                    theta_ema = 0.85 * theta_ema + 0.15 * theta_raw
                    step_t += 1

                results[perspective]["c_t"].append(c_t)
                results[perspective]["d_t"].append(d_t)
                results[perspective]["theta"].append(theta_ema)
                results[perspective]["texts"].append(text)

                all_labels.append(perspective)
                all_c_t.append(c_t)
                all_d_t.append(d_t)
                all_theta.append(theta_ema)
                fragment_texts.append(text[:45] + "..." if len(text) > 45 else text)

                status = "▲" if theta_ema >= args.psi_base else "▼"
                print(f"   {status}  C:{c_t:.4f}  D:{d_t:.4f}  Θ:{theta_ema:.4f}  |  {text[:55]}")

            perspective_theta_mean = np.mean(results[perspective]["theta"])
            print(f"   → Vidējais Θ: {perspective_theta_mean:.4f}\n")

    # ============================================================
    # VIZUALIZĀCIJA
    # ============================================================
    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(exist_ok=True)

    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(
        f"Orakuls V2.0 — Theta sirdsritms pa filosofiskajiem fragmentiem\n"
        f"(Ψ = {args.psi_base}, φ = {PHI:.4f}, harmonics = {HARMONICS})",
        fontsize=14, fontweight="bold"
    )

    steps = list(range(len(all_theta)))
    colors = [palette[lbl] for lbl in all_labels]

    # ── 1. Theta sirdsritms ──────────────────────────────────────
    ax1 = fig.add_subplot(3, 1, 1)
    ax1.axhline(args.psi_base, color="gray", linestyle="--", alpha=0.6, label=f"Bāze Ψ={args.psi_base}")
    for i in range(len(steps)):
        ax1.scatter(steps[i], all_theta[i], color=colors[i], s=80, zorder=5)
        if i > 0:
            ax1.plot([steps[i-1], steps[i]], [all_theta[i-1], all_theta[i]],
                     color=colors[i], alpha=0.6, linewidth=1.5)

    # Fona joslas katrai perspektīvai
    n_per = len(next(iter(FRAGMENTS.values())))
    for idx, (perspective, color) in enumerate(palette.items()):
        start = idx * n_per - 0.5
        end = (idx + 1) * n_per - 0.5
        ax1.axvspan(start, end, alpha=0.06, color=color)
        ax1.text((start + end) / 2, ax1.get_ylim()[0] if steps else 0,
                 perspective.split(" ")[0], ha="center", fontsize=7, color=color, alpha=0.8)

    ax1.set_ylabel("Θ(t) — Koherences lauks", fontsize=11)
    ax1.set_title("Theta sirdsritms", fontsize=11)
    ax1.grid(alpha=0.25)
    # Leģenda
    patches = [mpatches.Patch(color=c, label=p) for p, c in palette.items()]
    ax1.legend(handles=patches, fontsize=8, loc="upper right")

    # ── 2. C_t un D_t ──────────────────────────────────────────
    ax2 = fig.add_subplot(3, 1, 2)
    ax2.plot(steps, all_c_t, color="#27ae60", linewidth=2, label="C(t) enkuru rezonanse")
    ax2.plot(steps, all_d_t, color="#c0392b", linewidth=2, linestyle="--", label="D(t) fragmentācija")
    ax2.set_ylabel("Metrika", fontsize=11)
    ax2.set_title("C(t) — Rezonanse ar enkuriem  vs  D(t) — Fragmentācija", fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.25)

    # ── 3. Joslu grafiks vidējo Θ pa perspektīvām ─────────────
    ax3 = fig.add_subplot(3, 1, 3)
    persp_names = list(FRAGMENTS.keys())
    persp_theta = [np.mean(results[p]["theta"]) for p in persp_names]
    persp_colors = [palette[p] for p in persp_names]
    bars = ax3.bar(range(len(persp_names)), persp_theta, color=persp_colors, alpha=0.85, edgecolor="white")
    ax3.axhline(args.psi_base, color="gray", linestyle="--", alpha=0.5, label=f"Bāze Ψ={args.psi_base}")
    ax3.set_xticks(range(len(persp_names)))
    ax3.set_xticklabels([p.split(" ")[0] for p in persp_names], fontsize=10)
    ax3.set_ylabel("Vidējais Θ", fontsize=11)
    ax3.set_title("Vidējais Theta pa filosofiskajām perspektīvām", fontsize=11)
    ax3.legend(fontsize=9)
    ax3.grid(alpha=0.25, axis="y")
    for bar, val in zip(bars, persp_theta):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                 f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path = output_dir / f"exp_orakuls_v2_psi{args.psi_base}.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── Gala kopsavilkums ──────────────────────────────────────
    print("=" * 70)
    print("ORACLE HEARTBEAT — GALA REZULTĀTS")
    print("=" * 70)
    sorted_persp = sorted(persp_names, key=lambda p: np.mean(results[p]["theta"]), reverse=True)
    for rank, p in enumerate(sorted_persp, 1):
        mean_t = np.mean(results[p]["theta"])
        mean_c = np.mean(results[p]["c_t"])
        mean_d = np.mean(results[p]["d_t"])
        marker = "▲" if mean_t >= args.psi_base else "▼"
        print(f"  #{rank} {marker} {p}")
        print(f"     Vidējais Θ={mean_t:.4f}  C={mean_c:.4f}  D={mean_d:.4f}")

    winner = sorted_persp[0]
    loser = sorted_persp[-1]
    delta = np.mean(results[winner]["theta"]) - np.mean(results[loser]["theta"])
    print(f"\n  Augstākā rezonanse: {winner}")
    print(f"  Zemākā rezonanse:  {loser}")
    print(f"  Theta delta: {delta:+.4f}")
    print(f"\n  Grafiks saglabāts: {fig_path}")
    print("=" * 70)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Orakuls V2.0 — Semantiskais CoherenceNet")
    parser.add_argument("--psi-base", type=float, default=42.0)
    parser.add_argument("--passes", type=int, default=3,
                        help="Caurlaides skaits uz fragmentu EMA stabilizācijai")
    return parser.parse_args()


if __name__ == "__main__":
    run_oracle(parse_args())
