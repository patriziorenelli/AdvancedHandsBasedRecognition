from pathlib import Path
import torch


def load_ckpt_cpu(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def normalize_subject_id(raw_id: str) -> str:
    """Rimuove eventuale suffisso _L o _R per confrontare l'ID persona."""
    s = str(raw_id).strip()
    return s[:-2] if s.endswith(("_L", "_R")) else s


def get_subject_sets(
    ckpt_path: Path, normalize: bool = True
) -> dict[str, set[str]]:
    ckpt = load_ckpt_cpu(ckpt_path)
    sets = {}
    fmt = normalize_subject_id if normalize else lambda x: str(x).strip()

    if "subject_to_label" in ckpt and ckpt["subject_to_label"]:
        sets["train (subject_to_label)"] = {
            fmt(k) for k in ckpt["subject_to_label"].keys()
        }
    if "outer_test_subjects" in ckpt and ckpt["outer_test_subjects"]:
        sets["test (outer_test_subjects)"] = {
            fmt(k) for k in ckpt["outer_test_subjects"]
        }
    if isinstance(ckpt.get("split"), dict):
        for k, v in ckpt["split"].items():
            if isinstance(v, (list, tuple, set)):
                sets[f"split.{k}"] = {fmt(x) for x in v}
    return sets


def compare_pair(
    palm_path: Path, dorsal_path: Path, label: str, normalize: bool = True
):
    print(f"=== {label} ===")
    print(f"  Palmo : {palm_path}")
    print(f"  Dorso : {dorsal_path}")

    if not palm_path.exists() or not dorsal_path.exists():
        missing = [
            str(p) for p in (palm_path, dorsal_path) if not p.exists()
        ]
        print(f"  [ERRORE] File mancante: {', '.join(missing)}\n")
        return

    p_sets = get_subject_sets(palm_path, normalize=normalize)
    d_sets = get_subject_sets(dorsal_path, normalize=normalize)
    common_keys = sorted(set(p_sets.keys()) & set(d_sets.keys()))

    if not common_keys:
        print(
            "  [ATTENZIONE] Nessuna chiave comune trovata nei due"
            " checkpoint.\n"
        )
        return

    for key in common_keys:
        sp, sd = p_sets[key], d_sets[key]
        inter = sorted(sp & sd)
        only_p = sorted(sp - sd)
        only_d = sorted(sd - sp)

        print(f"\n  [{key}]")
        print(
            f"    Palmo: {len(sp)} | Dorso: {len(sd)} | INTERSEZIONE:"
            f" {len(inter)}"
        )

        if sp == sd:
            print("    Esito: [OK - IDENTICI AL 100%]")
        else:
            print(
                f"    Esito: [PARZIALI] {len(only_p)} solo Palmo | {len(only_d)}"
                " solo Dorso"
            )
            if only_p:
                print(f"      Solo nel Palmo ({len(only_p)}): {', '.join(only_p)}")
            if only_d:
                print(f"      Solo nel Dorso ({len(only_d)}): {', '.join(only_d)}")

    # Controllo incrociato anti-leakage (train di uno vs test dell'altro)
    if (
        "train (subject_to_label)" in p_sets
        and "test (outer_test_subjects)" in d_sets
    ):
        leak_p_in_d = sorted(
            p_sets["train (subject_to_label)"]
            & d_sets["test (outer_test_subjects)"]
        )
        leak_d_in_p = sorted(
            d_sets["train (subject_to_label)"]
            & p_sets["test (outer_test_subjects)"]
        )
        print(
            "\n  [Controllo Incrociato] Train Palmo ∩ Test Dorso:"
            f" {len(leak_p_in_d)} | Train Dorso ∩ Test Palmo:"
            f" {len(leak_d_in_p)}"
        )

    print()


if __name__ == "__main__":
    # 1. Confronto dei 4 fold della Nested Cross-Validation (single_side)
    for fold in range(1, 5):
        p_ckpt = Path(
            f"palm_model_single_side/nested_cv/palm_outer_fold_0{fold}.pt"
        )
        d_ckpt = Path(
            f"dorsal_model_single_side/nested_cv/dorsal_outer_fold_0{fold}.pt"
        )
        compare_pair(
            p_ckpt,
            d_ckpt,
            f"OUTER FOLD 0{fold} (PALMO vs DORSO)",
            normalize=True,
        )

    # 2. (Opzionale) Confronto anche dei modelli finali se presenti
    final_pairs = [
        (
            Path("models_final/palm_embedding_final_single_side.pt"),
            Path("models_final_dorsal/dorsal_embedding_final_single_side.pt"),
            "MODELLO FINALE SINGLE_SIDE (PALMO vs DORSO)",
        ),
        (
            Path("models_final/palm_embedding_final.pt"),
            Path("models_final_dorsal/dorsal_embedding_final.pt"),
            "MODELLO FINALE STANDARD (PALMO vs DORSO)",
        ),
    ]
    for p_ckpt, d_ckpt, title in final_pairs:
        if p_ckpt.exists() and d_ckpt.exists():
            compare_pair(p_ckpt, d_ckpt, title, normalize=True)