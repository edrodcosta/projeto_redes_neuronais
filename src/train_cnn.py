import random
from pathlib import Path
import pandas as pd


def encontrar_raiz_projeto() -> Path:
    caminho_atual = Path(__file__).resolve().parent
    for parent in [caminho_atual] + list(caminho_atual.parents):
        if (parent / "README.md").exists():
            return parent
    return caminho_atual.parent


def dividir_pastas_em_dataframes(
    caminho_processed: Path,
    extensoes_validas: set[str],
    prop_teste: float = 0.20,
    prop_val: float = 0.10,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Divide cada subpasta de data/processed em 20% teste, 10% validação e 70% treino.
    Não cria pastas no disco; devolve (df_train, df_val, df_test).
    """
    if not caminho_processed.exists():
        raise FileNotFoundError(f"Diretório não encontrado: '{caminho_processed}'")

    rng = random.Random(seed)
    registos = {"train": [], "val": [], "test": []}

    for pasta in sorted(caminho_processed.iterdir()):
        if not pasta.is_dir():
            continue

        imagens = sorted(
            f
            for f in pasta.iterdir()
            if f.is_file() and f.suffix.lower() in extensoes_validas
        )
        total = len(imagens)
        if total == 0:
            continue

        baralhadas = imagens.copy()
        rng.shuffle(baralhadas)

        n_teste = int(total * prop_teste)
        n_val = int(total * prop_val)

        if total >= 3:
            if n_teste == 0:
                n_teste = 1
            if n_val == 0:
                n_val = 1
            while n_teste + n_val >= total:
                if n_teste > 1:
                    n_teste -= 1
                elif n_val > 1:
                    n_val -= 1
                else:
                    break

        splits_pasta = {
            "test": baralhadas[:n_teste],
            "val": baralhadas[n_teste : n_teste + n_val],
            "train": baralhadas[n_teste + n_val :],
        }

        for split_nome, ficheiros in splits_pasta.items():
            for img_path in ficheiros:
                registos[split_nome].append(
                    {"caminho": str(img_path), "label": pasta.name}
                )

    colunas = ["caminho", "label"]
    df_train = pd.DataFrame(registos["train"], columns=colunas)
    df_val = pd.DataFrame(registos["val"], columns=colunas)
    df_test = pd.DataFrame(registos["test"], columns=colunas)

    return df_train, df_val, df_test


def treinar_cnn(df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame):
    pass
    # Aqui entra o seu DataLoader / modelo (PyTorch, TensorFlow/Keras, etc.)


if __name__ == "__main__":
    raiz = encontrar_raiz_projeto()
    caminho_processed = raiz / "data" / "processed"
    extensoes_validas = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}

    df_train, df_val, df_test = dividir_pastas_em_dataframes(
        caminho_processed=caminho_processed,
        extensoes_validas=extensoes_validas,
        prop_teste=0.20,
        prop_val=0.10,
        seed=42,
    )

    print(
        f"\nPronto para o treino da CNN... "
        f"Treino: {len(df_train)} | "
        f"Validação: {len(df_val)} | "
        f"Teste: {len(df_test)}"
    )

    treinar_cnn(df_train, df_val, df_test)