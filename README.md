# Classificação de frutas e legumes: saudáveis vs. podres

Projeto de classificação de imagens com redes neuronais convolucionais. É utilizado o modelo **YOLO11s-cls** (Ultralytics), pré-treinado, ajustado (*fine-tuning*) para distinguir 14 tipos de frutas e legumes no estado **saudável** (*Healthy*) ou **podre** (*Rotten*), num total de **28 classes**.

O repositório inclui o pipeline completo: preparação dos dados, treino e avaliação do modelo, e inferência sobre imagens e em tempo real através da câmara.

---

## Classes

| Fruto / legume | Classes |
|---|---|
| Apple, Banana, Bellpepper, Carrot, Cucumber, Grape, Guava, Jujube, Mango, Orange, Pomegranate, Potato, Strawberry, Tomato | `<Fruto>__Healthy` e `<Fruto>__Rotten` |

---

## Estrutura do projeto

```
projeto_redes_neuronais/
├── data/                          # Não versionado (ver secção "Dataset")
│   ├── raw/                       # Dataset original, uma subpasta por classe
│   ├── processed/                 # Gerado por processamento_dados.py
│   └── yolo11_cls/                # Gerado por train_cnn.py (train/val/test)
├── runs/
│   ├── classify/yolo11s/          # Resultados do treino
│   │   ├── weights/best.pt        # Pesos do melhor modelo
│   │   ├── weights/last.pt        # Pesos da última época
│   │   ├── results.csv / .png     # Métricas por época
│   │   └── confusion_matrix*.png  # Matrizes de confusão
│   └── inferencia/                # Registos da câmara e análise do limiar
├── src/
│   ├── processamento_dados.py     # Preparação das imagens (raw -> processed)
│   ├── train_cnn.py               # Divisão do dataset, treino e avaliação
│   └── classificar.py             # Inferência: imagem, câmara e análise do limiar
├── yolo11s-cls.pt                 # Modelo base pré-treinado
├── requirements.txt
└── README.md
```

---

## Instalação

Requer Python 3.10 ou superior.

```bash
pip install -r requirements.txt
```

O PyTorch é instalado automaticamente como dependência do `ultralytics`. Para treinar com GPU, recomenda-se instalar previamente a versão do PyTorch adequada à placa gráfica (ver [pytorch.org](https://pytorch.org/get-started/locally/)).

---

## Dataset

O dataset não é versionado no repositório devido ao seu tamanho. Cada utilizador deve colocá-lo localmente em `data/raw/`, com uma subpasta por classe:

```
data/raw/
├── Apple__Healthy/
├── Apple__Rotten/
├── Banana__Healthy/
├── ...
└── Tomato__Rotten/
```

---

## Utilização

Todos os comandos devem ser executados a partir da raiz do projeto.

### 1. Preparação dos dados

```bash
python src/processamento_dados.py
```

Lê as imagens de `data/raw/` e gera `data/processed/`.

### 2. Treino e avaliação

```bash
python src/train_cnn.py
```

Este script:

1. divide as imagens de `data/processed/`, por classe, em **70% treino**, **10% validação** e **20% teste** (semente 42, para reprodutibilidade);
2. organiza os conjuntos em `data/yolo11_cls/{train,val,test}/<classe>/`, no formato exigido pelo Ultralytics (a pasta é recriada em cada execução);
3. treina o YOLO11s-cls a partir dos pesos pré-treinados `yolo11s-cls.pt`;
4. avalia o modelo no conjunto de teste.

| Parâmetro | Valor |
|---|---|
| Épocas (máximo) | 50 |
| *Early stopping* (`patience`) | 10 |
| Tamanho da imagem | 224 × 224 |
| *Batch* | 32 |

Os resultados são guardados em `runs/classify/yolo11s/`.

### 3. Inferência

O script `classificar.py` usa, por omissão, os pesos `runs/classify/yolo11s/weights/best.pt`.

**Classificar uma imagem**

```bash
python src/classificar.py imagem caminho/para/foto.jpg
```

Mostra as 5 classes mais prováveis e o resultado final.

**Classificação em tempo real com a câmara**

```bash
python src/classificar.py camara
```

Mostra a classificação atual sobre a imagem e conta os frutos que passam à frente da câmara. Teclas: `q`/`Esc` para sair e `r` para recomeçar a contagem. No final, é apresentado um resumo (fruto × estado) e o registo completo é guardado em CSV em `runs/inferencia/`.

**Análise do limiar de confiança**

```bash
python src/classificar.py limiar
```

Classifica o conjunto de validação e mostra, para vários limiares, a cobertura (percentagem de imagens aceites) e a exatidão nas imagens aceites. Gera um gráfico e uma tabela em `runs/inferencia/` para apoiar a escolha do limiar.

**Opções comuns**

| Opção | Descrição | Por omissão |
|---|---|---|
| `--limiar` | Confiança mínima (0–1) para aceitar uma classe | `0.70` |
| `--pesos` | Caminho para os pesos do modelo | `runs/classify/yolo11s/weights/best.pt` |
| `--indice` | Índice da câmara (modo `camara`) | `0` |
| `--device` | `cpu`, `0` (GPU), ... | automático |

Para ver todas as opções: `python src/classificar.py <modo> --help`.

---

## Limiar de confiança

A cabeça de classificação do YOLO11 produz 28 valores (*logits*), convertidos em probabilidades pela função **softmax**. A confiança de uma previsão corresponde à maior dessas probabilidades. Quando é inferior ao limiar definido, o resultado é apresentado como **Incerto** em vez de uma classe.

Na câmara, o limiar é aplicado em dois momentos:

1. **frame a frame**, para decidir se existe um fruto a classificar;
2. **à média das probabilidades** de todas as frames de cada fruto, para validar a classificação final.

---

## Contagem de frutos na câmara

Como o modelo é de classificação (classifica a imagem inteira e não localiza objetos), a contagem baseia-se na continuidade temporal das previsões:

- um fruto é **registado** quando a mesma classe se mantém confiante durante várias frames seguidas;
- considera-se que o fruto **saiu** quando a confiança desce abaixo do limiar durante várias frames;
- uma **mudança de classe** prolongada é interpretada como a troca para um novo fruto; mudanças breves são tratadas como ruído.

Estes valores podem ser ajustados com `--frames-confirmar`, `--frames-ausencia`, `--frames-mudanca` e `--janela`.

---

## Limitações

- **Um fruto de cada vez:** vários frutos visíveis em simultâneo são contados como um só, e dois frutos seguidos da mesma classe sem intervalo entre eles também.
- **Zona analisada:** o modelo analisa apenas o quadrado central da imagem (redimensionamento do lado menor para 224 píxeis, seguido de corte central). Objetos fora dessa zona não são considerados.
- **Ausência de classe "fundo":** o softmax distribui sempre a probabilidade pelas 28 classes conhecidas. Imagens sem qualquer fruto podem, por isso, ser classificadas com confiança elevada.
- **Diferença de domínio:** as imagens da câmara (iluminação, fundo, distância) diferem das imagens de treino, o que pode reduzir a confiança e a exatidão em relação aos resultados obtidos no conjunto de teste.

Trabalho futuro: acrescentar uma classe de fundo (*Background*), fazer *fine-tuning* com imagens captadas pela câmara e calibrar as probabilidades (por exemplo, com *temperature scaling*).