import random
from pathlib import Path
import pandas as pd
import shutil
from ultralytics import YOLO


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


def treinar_cnn(df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    epochs: int = 50,
    imgsz: int = 224,
    batch: int = 32):

    raiz = encontrar_raiz_projeto()
    caminho_dataset = raiz / "data" / "yolo11_cls"

    if caminho_dataset.exists():
        shutil.rmtree(caminho_dataset)
    
    dataframes = {
        "train": df_train,
        "val": df_val,
        "test": df_test,
    }

    for split, df in dataframes.items():

        for _, registo in df.iterrows():

            caminho_imagem = Path(registo["caminho"])
            classe = str(registo["label"])

            if not caminho_imagem.exists():
                print(f"Imagem não encontrada: {caminho_imagem}")
                continue

            pasta_destino = caminho_dataset / split / classe
            pasta_destino.mkdir(parents=True, exist_ok=True)

            shutil.copy2(
                caminho_imagem,
                pasta_destino / caminho_imagem.name
            )

    model = YOLO("yolo11s-cls.pt")

    resultados = model.train(
        data=str(caminho_dataset),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=10,
        project=str(raiz / "runs" / "classify"),
        name="yolo11s",
        exist_ok=True,
    )

    metricas_teste = model.val(
        data=str(caminho_dataset),
        split="test",
        imgsz=imgsz,
        batch=batch,
    )

    print("\nTreino concluído!")
    print(f"Resultados: {raiz / 'runs' / 'classify' / 'yolo11s'}")

    return model, resultados, metricas_teste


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

    model, resultados, metricas = treinar_cnn(
        df_train,
        df_val,
        df_test,
        epochs=50,
        imgsz=224,
        batch=32,
    )