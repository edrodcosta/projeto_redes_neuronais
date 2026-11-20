## Dataset e preparação dos dados

O dataset bruto não é versionado no repositório devido ao seu tamanho; cada utilizador deve colocá-lo localmente em `data/raw/` antes de executar o código.

### 1. Estrutura esperada do dataset
Coloque as imagens organizadas por classe (subpastas) dentro de `data/raw/`:

```text
projeto_redes_neuronais/
├── data/
│   ├── raw/          # Dataset original (colocar manualmente)
│   └── processed/    # Gerado automaticamente (ignorado pelo Git)
└── src/
    ├── processamento_dados.py
    └── train_cnn.py