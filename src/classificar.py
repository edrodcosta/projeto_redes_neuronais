from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}
LIMIAR_PADRAO = 0.70


# --------------------------------------------------------------------------- #
# Utilitários
# --------------------------------------------------------------------------- #
def encontrar_raiz_projeto() -> Path:
    caminho_atual = Path(__file__).resolve().parent
    for parent in [caminho_atual] + list(caminho_atual.parents):
        if (parent / "README.md").exists():
            return parent
    return caminho_atual.parent


def separar_classe(nome: str) -> tuple[str, str]:
    """'Apple__Rotten' -> ('Apple', 'Rotten')."""
    if "__" in nome:
        fruto, estado = nome.split("__", 1)
    elif "_" in nome:
        fruto, estado = nome.rsplit("_", 1)
    else:
        fruto, estado = nome, ""
    return fruto, estado


def formatar_classe(nome: str) -> str:
    fruto, estado = separar_classe(nome)
    return f"{fruto} — {estado}" if estado else fruto


def carregar_modelo(pesos: Path) -> YOLO:
    print(f"A carregar o modelo: {pesos}", flush=True)
    if not pesos.exists():
        sys.exit(f"Pesos não encontrados: {pesos}")
    modelo = YOLO(str(pesos))
    if modelo.task != "classify":
        sys.exit(f"O modelo em {pesos} não é de classificação (task={modelo.task}).")
    return modelo


def obter_probs(modelo: YOLO, fonte, args) -> np.ndarray:
    """Devolve o vetor de probabilidades (saída softmax) para uma imagem.

    `fonte` pode ser um caminho ou um frame BGR do OpenCV
    (o ultralytics converte BGR->RGB e aplica o mesmo redimensionamento da validação).
    """
    resultado = modelo.predict(fonte, imgsz=args.imgsz, device=args.device, verbose=False)[0]
    return resultado.probs.data.cpu().numpy()


# --------------------------------------------------------------------------- #
# Modo 1 — imagem
# --------------------------------------------------------------------------- #
def modo_imagem(args) -> None:
    caminho = Path(args.caminho)
    if not caminho.is_file():
        sys.exit(f"Imagem não encontrada: {caminho}")
    if caminho.suffix.lower() not in EXTENSOES_IMAGEM:
        sys.exit(
            f"'{caminho.name}' não parece ser uma imagem ({caminho.suffix}). "
            f"Formatos aceites: {', '.join(sorted(EXTENSOES_IMAGEM))}"
        )

    modelo = carregar_modelo(args.pesos)
    nomes = modelo.names
    probs = obter_probs(modelo, str(caminho), args)

    ordem = np.argsort(probs)[::-1][: args.top]
    print(f"\nImagem: {caminho}")
    print(f"Top-{len(ordem)}:")
    for pos, idx in enumerate(ordem, start=1):
        barra = "█" * int(round(probs[idx] * 20))
        print(f"  {pos}. {nomes[idx]:<22} {probs[idx]:7.2%}  {barra}")

    melhor = int(ordem[0])
    conf = float(probs[melhor])
    if conf >= args.limiar:
        print(f"\nResultado: {formatar_classe(nomes[melhor])} ({conf:.1%})\n")
    else:
        print(
            f"\nResultado: Incerto — melhor palpite {formatar_classe(nomes[melhor])} "
            f"({conf:.1%} < limiar {args.limiar:.0%})\n"
        )


# --------------------------------------------------------------------------- #
# Contagem de frutos na câmara
# --------------------------------------------------------------------------- #
@dataclass
class Evento:
    frame_inicio: int
    t_inicio: float
    soma_probs: np.ndarray
    n_frames: int = 1
    frame_fim: int = 0
    t_fim: float = 0.0


class ContadorFrutos:
    """Regista cada fruto que passa à frente da câmara.

    Como o modelo é de classificação (não deteta posições), assume-se que aparece
    UM fruto de cada vez. Um fruto é registado quando:
      1. a previsão (média das últimas `janela` frames) tem confiança >= limiar
         e mantém a mesma classe durante `frames_confirmar` frames seguidas;
      2. o fruto "sai" quando a confiança fica abaixo do limiar durante
         `frames_ausencia` frames, ou quando outra classe se mantém confiante
         durante `frames_mudanca` frames (troca direta de fruto).
    A classe final de cada fruto é a média das probabilidades de todas as frames
    em que esteve presente.
    """

    def __init__(self, nomes: dict, limiar: float, janela: int = 5,
                 frames_confirmar: int = 5, frames_ausencia: int = 8,
                 frames_mudanca: int = 15, fps: float = 30.0):
        self.nomes = nomes
        self.limiar = limiar
        self.janela = janela
        self.frames_confirmar = frames_confirmar
        self.frames_ausencia = frames_ausencia
        self.frames_mudanca = frames_mudanca
        self._fps = fps
        self.reiniciar()

    def reiniciar(self) -> None:
        self.historico: deque[np.ndarray] = deque(maxlen=self.janela)
        self.evento: Evento | None = None
        self.candidata: int | None = None
        self.cont_candidata = 0
        self.cont_ausencia = 0
        self.cont_mudanca = 0
        self.pendentes: list[np.ndarray] = []  # frames com outra classe (possível troca)
        self.registos: list[dict] = []
        self.ultimo_frame = 0
        self.ultimo_t = 0.0

    # estado atual (para mostrar no ecrã)
    def previsao_atual(self) -> tuple[int, float]:
        media = np.mean(self.historico, axis=0)
        idx = int(np.argmax(media))
        return idx, float(media[idx])

    def atualizar(self, probs: np.ndarray, frame: int, t: float) -> dict | None:
        """Processa uma frame. Devolve o registo se um fruto acabou de ser fechado."""
        self.historico.append(probs)
        self.ultimo_frame, self.ultimo_t = frame, t
        classe, conf = self.previsao_atual()
        confiante = conf >= self.limiar
        fechado = None

        if self.evento is None:
            if confiante and classe == self.candidata:
                self.cont_candidata += 1
            else:
                self.candidata = classe if confiante else None
                self.cont_candidata = 1 if confiante else 0
            if self.cont_candidata >= self.frames_confirmar:
                self._abrir(probs, frame, t)
            return None

        classe_evento = int(np.argmax(self.evento.soma_probs))
        if confiante:
            self.cont_ausencia = 0
            if classe != classe_evento:
                # outra classe: guarda à parte até se confirmar (ou não) a troca de fruto
                self.pendentes.append(probs)
                self.cont_mudanca += 1
                if self.cont_mudanca >= self.frames_mudanca:
                    novas = self.pendentes
                    fechado = self._fechar()
                    n = len(novas)
                    self._abrir(np.sum(novas, axis=0), frame - n + 1,
                                t - (n - 1) / max(self._fps, 1e-6))
                    self.evento.n_frames = n
                    self.evento.frame_fim, self.evento.t_fim = frame, t
            else:
                # mesma classe: as frames pendentes eram ruído, pertencem a este fruto
                for pr in self.pendentes + [probs]:
                    self.evento.soma_probs += pr
                    self.evento.n_frames += 1
                self.pendentes, self.cont_mudanca = [], 0
                self.evento.frame_fim, self.evento.t_fim = frame, t
        else:
            self.cont_ausencia += 1
            if self.cont_ausencia >= self.frames_ausencia:
                fechado = self._fechar()
        return fechado

    def terminar(self) -> dict | None:
        return self._fechar() if self.evento is not None else None

    def _abrir(self, probs: np.ndarray, frame: int, t: float) -> None:
        self.evento = Evento(frame, t, probs.astype(np.float64).copy(), 1, frame, t)
        self.candidata, self.cont_candidata = None, 0
        self.pendentes = []
        self.cont_ausencia = self.cont_mudanca = 0

    def _fechar(self) -> dict:
        ev = self.evento
        media = ev.soma_probs / ev.n_frames
        idx = int(np.argmax(media))
        conf = float(media[idx])
        incerto = conf < self.limiar  # o limiar também se aplica à média final
        fruto, estado = ("Incerto", "Incerto") if incerto else separar_classe(self.nomes[idx])
        registo = {
            "n": len(self.registos) + 1,
            "fruto": fruto,
            "estado": estado,
            "incerto": incerto,
            "melhor_palpite": self.nomes[idx],
            "confianca_media": round(conf, 4),
            "frame_inicio": ev.frame_inicio,
            "frame_fim": ev.frame_fim,
            "t_inicio_s": round(ev.t_inicio, 2),
            "t_fim_s": round(ev.t_fim, 2),
            "frames": ev.n_frames,
        }
        self.registos.append(registo)
        self.evento = None
        self.cont_ausencia = self.cont_mudanca = 0
        self.pendentes = []
        return registo


def escrever_texto(img, texto, pos, escala=0.7, cor=(255, 255, 255), fundo=(0, 0, 0)):
    """Texto com fundo escuro para ser legível sobre qualquer imagem."""
    fonte = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), base = cv2.getTextSize(texto, fonte, escala, 2)
    x, y = pos
    cv2.rectangle(img, (x - 4, y - h - 6), (x + w + 4, y + base + 2), fundo, -1)
    cv2.putText(img, texto, (x, y), fonte, escala, cor, 2, cv2.LINE_AA)


def desenhar_painel(frame, contador: ContadorFrutos) -> None:
    nomes = contador.nomes
    classe, conf = contador.previsao_atual()
    if conf >= contador.limiar:
        _, estado = separar_classe(nomes[classe])
        cor = (80, 220, 80) if estado.lower() == "healthy" else (60, 60, 240)
        texto = f"{formatar_classe(nomes[classe]).replace('—', '-')}  {conf:.0%}"
    else:
        cor = (200, 200, 200)
        texto = f"Incerto ({conf:.0%})"
    escrever_texto(frame, texto, (12, 32), 0.9, cor)

    estado_reg = "a registar..." if contador.evento is not None else ""
    escrever_texto(frame, f"Frutos registados: {len(contador.registos)} {estado_reg}", (12, 68), 0.6)

    for i, reg in enumerate(contador.registos[-5:][::-1]):
        if reg["incerto"]:
            linha = f"#{reg['n']} Incerto ({reg['confianca_media']:.0%})"
        else:
            linha = f"#{reg['n']} {reg['fruto']} - {reg['estado']} ({reg['confianca_media']:.0%})"
        escrever_texto(frame, linha, (12, 100 + 26 * i), 0.5, (230, 230, 230))


def imprimir_registo(reg: dict, limiar: float) -> None:
    minutos, segundos = divmod(reg["t_inicio_s"], 60)
    instante = f"aos {int(minutos):02d}:{segundos:04.1f}"
    if reg["incerto"]:
        print(f"\r  [?] Fruto #{reg['n']}: Incerto — melhor palpite "
              f"{formatar_classe(reg['melhor_palpite'])} "
              f"({reg['confianca_media']:.1%} < limiar {limiar:.0%}) {instante}")
    else:
        print(f"\r  [+] Fruto #{reg['n']}: {reg['fruto']} — {reg['estado']} "
              f"({reg['confianca_media']:.1%}) {instante}")


def guardar_resumo(registos: list[dict], raiz: Path, origem: str) -> None:
    print("\n" + "=" * 60)
    if not registos:
        print("Nenhum fruto registado.")
        print("=" * 60)
        return

    df = pd.DataFrame(registos)
    pasta = raiz / "runs" / "inferencia"
    pasta.mkdir(parents=True, exist_ok=True)
    carimbo = datetime.now().strftime("%Y%m%d_%H%M%S")
    caminho_csv = pasta / f"registo_{origem}_{carimbo}.csv"
    df.to_csv(caminho_csv, index=False, encoding="utf-8-sig")

    certos = df[~df["incerto"]]
    incertos = df[df["incerto"]]
    print(f"Resumo — {len(df)} frutos registados "
          f"({len(certos)} classificados, {len(incertos)} incertos)\n")
    if len(certos):
        resumo = pd.crosstab(certos["fruto"], certos["estado"], margins=True, margins_name="Total")
        print(resumo.to_string())
    if len(incertos):
        print(f"\nIncertos (confiança média abaixo do limiar): {len(incertos)}")
        for _, r in incertos.iterrows():
            print(f"  #{r['n']}: melhor palpite {formatar_classe(r['melhor_palpite'])} "
                  f"({r['confianca_media']:.1%})")
    print(f"\nRegisto completo guardado em: {caminho_csv}")
    print("=" * 60)


# --------------------------------------------------------------------------- #
# Modo 2 — câmara
# --------------------------------------------------------------------------- #
def modo_camara(args) -> None:
    modelo = carregar_modelo(args.pesos)
    raiz = encontrar_raiz_projeto()
    fonte = args.indice

    print(f"A abrir a câmara {fonte}...", flush=True)
    cap = None
    if os.name == "nt":
        cap = cv2.VideoCapture(fonte, cv2.CAP_DSHOW)  # abre mais depressa no Windows
        if not cap.isOpened():
            cap.release()
            cap = None
    if cap is None:
        cap = cv2.VideoCapture(fonte)
    if not cap.isOpened():
        sys.exit(f"Não foi possível abrir a câmara: {fonte}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    contador = ContadorFrutos(
        modelo.names, args.limiar,
        janela=args.janela,
        frames_confirmar=args.frames_confirmar,
        frames_ausencia=args.frames_ausencia,
        frames_mudanca=args.frames_mudanca,
        fps=fps,
    )
    janela_nome = "Classificacao de frutos (q = sair, r = recomecar)"
    mostrar = not args.sem_janela

    print(f"\nA processar câmara {fonte} "
          f"(limiar = {args.limiar:.0%}). Coloque um fruto de cada vez.\n")

    t0 = time.perf_counter()
    n_frame = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.perf_counter() - t0

            probs = obter_probs(modelo, frame, args)
            registo = contador.atualizar(probs, n_frame, t)
            if registo:
                imprimir_registo(registo, args.limiar)

            if mostrar:
                # reduz só a imagem mostrada (a classificação usa a frame original)
                h, w = frame.shape[:2]
                escala = min(1.0, args.altura_max / h, (args.altura_max * 16 / 9) / w)
                ecra = cv2.resize(frame, (int(w * escala), int(h * escala)),
                                  interpolation=cv2.INTER_AREA) if escala < 1 else frame
                desenhar_painel(ecra, contador)
                cv2.imshow(janela_nome, ecra)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla in (ord("q"), 27):
                    break
                if tecla == ord("r"):
                    contador.reiniciar()
                    print("  [contagem reiniciada]")
            n_frame += 1
    finally:
        cap.release()
        if mostrar:
            cv2.destroyAllWindows()

    registo = contador.terminar()
    if registo:
        imprimir_registo(registo, args.limiar)
    guardar_resumo(contador.registos, raiz, "camara")


# --------------------------------------------------------------------------- #
# Modo 3 — análise do limiar
# --------------------------------------------------------------------------- #
def modo_limiar(args) -> None:
    raiz = encontrar_raiz_projeto()
    pasta = raiz / "data" / "yolo11_cls" / args.split
    if not pasta.exists():
        sys.exit(f"Pasta não encontrada: {pasta}")

    modelo = carregar_modelo(args.pesos)
    nome_para_idx = {v: k for k, v in modelo.names.items()}

    caminhos, verdadeiros = [], []
    for pasta_classe in sorted(p for p in pasta.iterdir() if p.is_dir()):
        if pasta_classe.name not in nome_para_idx:
            print(f"Aviso: a classe '{pasta_classe.name}' não existe no modelo — ignorada.")
            continue
        for f in sorted(pasta_classe.iterdir()):
            if f.suffix.lower() in EXTENSOES_IMAGEM:
                caminhos.append(str(f))
                verdadeiros.append(nome_para_idx[pasta_classe.name])

    print(f"\nA classificar {len(caminhos)} imagens do split '{args.split}'...")
    confs, previstos = [], []
    for res in modelo.predict(caminhos, imgsz=args.imgsz, device=args.device,
                              stream=True, verbose=False, batch=32):
        confs.append(float(res.probs.top1conf))
        previstos.append(int(res.probs.top1))
    confs = np.array(confs)
    certos = np.array(previstos) == np.array(verdadeiros)
    n_erros = int((~certos).sum())

    print(f"Exatidão global (sem limiar): {certos.mean():.2%}  —  {n_erros} erros")
    print(f"Confiança média: corretas {confs[certos].mean():.1%}"
          + (f" | erradas {confs[~certos].mean():.1%}" if n_erros else ""))

    limiares = np.round(np.arange(0.30, 0.96, 0.05), 2)
    linhas = []
    for lim in limiares:
        aceites = confs >= lim
        linhas.append({
            "limiar": lim,
            "cobertura": aceites.mean(),
            "exatidao_aceites": certos[aceites].mean() if aceites.any() else np.nan,
            "erros_rejeitados": ((~certos) & ~aceites).sum() / n_erros if n_erros else np.nan,
            "certos_rejeitados": (certos & ~aceites).sum(),
        })
    tabela = pd.DataFrame(linhas)

    print("\n limiar | cobertura | exatidão nas aceites | erros apanhados | corretas perdidas")
    for _, l in tabela.iterrows():
        erros_txt = f"{l.erros_rejeitados:>14.0%}" if n_erros else f"{'—':>14}"
        exat_txt = f"{l.exatidao_aceites:>19.2%}" if not np.isnan(l.exatidao_aceites) else f"{'—':>19}"
        print(f"  {l.limiar:.2f}  | {l.cobertura:>8.1%}  | {exat_txt}  |"
              f"{erros_txt}  | {int(l.certos_rejeitados):>8}")

    # gráfico para o relatório
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.linspace(0, 1, 41)
    ax1.hist(confs[certos], bins=bins, alpha=0.75, label="Corretas", color="#2a9d8f")
    if n_erros:
        ax1.hist(confs[~certos], bins=bins, alpha=0.85, label="Erradas", color="#e76f51")
    ax1.axvline(args.limiar, ls="--", color="k", lw=1, label=f"Limiar atual ({args.limiar:.2f})")
    ax1.set_yscale("log")
    ax1.set_xlabel("Probabilidade máxima (softmax)")
    ax1.set_ylabel("N.º de imagens (escala log)")
    ax1.set_title("Distribuição da confiança")
    ax1.legend()

    ax2.plot(tabela.limiar, tabela.cobertura, "o-", label="Cobertura", color="#264653")
    ax2.plot(tabela.limiar, tabela.exatidao_aceites, "s-", label="Exatidão nas aceites", color="#2a9d8f")
    ax2.set_xlabel("Limiar")
    ax2.set_title("Compromisso cobertura vs. exatidão")
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig.tight_layout()

    saida = raiz / "runs" / "inferencia"
    saida.mkdir(parents=True, exist_ok=True)
    fig.savefig(saida / f"analise_limiar_{args.split}.png", dpi=150)
    tabela.to_csv(saida / f"analise_limiar_{args.split}.csv", index=False)
    print(f"\nGráfico e tabela guardados em: {saida}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def construir_parser() -> argparse.ArgumentParser:
    raiz = encontrar_raiz_projeto()
    pesos_padrao = raiz / "runs" / "classify" / "yolo11s" / "weights" / "best.pt"

    comum = argparse.ArgumentParser(add_help=False)
    comum.add_argument("--pesos", type=Path, default=pesos_padrao, help="caminho para o best.pt")
    comum.add_argument("--limiar", type=float, default=LIMIAR_PADRAO,
                       help=f"confiança mínima (0-1) para aceitar a classe (padrão {LIMIAR_PADRAO})")
    comum.add_argument("--imgsz", type=int, default=224, help="tamanho usado no treino (224)")
    comum.add_argument("--device", default=None, help="'cpu', '0' (GPU), ... — por omissão, automático")

    stream = argparse.ArgumentParser(add_help=False)
    stream.add_argument("--sem-janela", action="store_true",
                        help="não mostrar a janela (para sair, Ctrl+C no terminal)")
    stream.add_argument("--altura-max", type=int, default=720,
                        help="altura máxima da janela em píxeis (imagens maiores são reduzidas)")
    stream.add_argument("--janela", type=int, default=5, help="frames usadas na média móvel")
    stream.add_argument("--frames-confirmar", type=int, default=5,
                        help="frames seguidas confiantes para registar um fruto")
    stream.add_argument("--frames-ausencia", type=int, default=8,
                        help="frames seguidas sem confiança para considerar que o fruto saiu")
    stream.add_argument("--frames-mudanca", type=int, default=15,
                        help="frames seguidas com outra classe para considerar troca de fruto")

    parser = argparse.ArgumentParser(description="Classificação de frutos com YOLO11s-cls")
    sub = parser.add_subparsers(dest="modo", required=True)

    p = sub.add_parser("imagem", parents=[comum], help="classificar uma imagem")
    p.add_argument("caminho")
    p.add_argument("--top", type=int, default=5, help="n.º de classes a mostrar")
    p.set_defaults(func=modo_imagem)

    p = sub.add_parser("camara", parents=[comum, stream], help="classificação em tempo real")
    p.add_argument("--indice", type=int, default=0, help="índice da câmara (0 = webcam)")
    p.set_defaults(func=modo_camara)

    p = sub.add_parser("limiar", parents=[comum], help="analisar a confiança para escolher o limiar")
    p.add_argument("--split", default="val", choices=["val", "test", "train"],
                   help="split a usar (padrão: val, para não 'espreitar' o teste)")
    p.set_defaults(func=modo_limiar)
    return parser


if __name__ == "__main__":
    print("classificar.py — a iniciar...", flush=True)
    args = construir_parser().parse_args()
    if not 0.0 <= args.limiar <= 1.0:
        sys.exit("O limiar tem de estar entre 0 e 1.")
    args.func(args)

#python src/classificar.py camara