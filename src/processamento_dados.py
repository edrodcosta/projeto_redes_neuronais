from pathlib import Path
from PIL import Image

def encontrar_raiz_projeto():

    caminho_atual = Path(__file__).resolve().parent

    for parent in [caminho_atual] + list(caminho_atual.parents):
        if (parent / "README.md").exists():
            return parent
            
    return caminho_atual.parent

def contagem_imagens_raw(caminho_raw, extensoes_validas):

    resultados = []
    
    if not caminho_raw.exists():
        print(f"O diretório '{caminho_raw}' não foi encontrado.")
        return resultados

    for pasta in sorted(caminho_raw.iterdir()):
        if pasta.is_dir():
            num_imagens = sum(
                1 for f in pasta.iterdir() 
                if f.is_file() and f.suffix.lower() in extensoes_validas
            )
            
            resultados.append((pasta.name, num_imagens))
            
    return resultados

def contagem_imagens_processed(caminho_processed, extensoes_validas):

    resultados = []
    
    if not caminho_processed.exists():
        print(f"O diretório '{caminho_processed}' não foi encontrado.")
        return resultados

    for pasta in sorted(caminho_processed.iterdir()):
        if pasta.is_dir():
            num_imagens = sum(
                1 for f in pasta.iterdir() 
                if f.is_file() and f.suffix.lower() in extensoes_validas
            )
            
            resultados.append((pasta.name, num_imagens))
            
    return resultados


def processar_pastas_pequenas(tuplos_imagens, limite_imagens, caminho_processed, extensoes_validas):

    raiz_projeto = encontrar_raiz_projeto()
    caminho_raw = raiz_projeto / "data" / "raw"

    caminho_processed.mkdir(parents=True, exist_ok=True)

    for nome_pasta, num_imagens in tuplos_imagens:
        pasta_raw = caminho_raw / nome_pasta
        pasta_destino = caminho_processed / nome_pasta
        
        print(f"\n📁 Pasta '{nome_pasta}': {num_imagens} imagens registadas.")

        imagens = [
            f for f in pasta_raw.iterdir() 
            if f.is_file() and f.suffix.lower() in extensoes_validas
                    ]

        pasta_destino.mkdir(parents=True, exist_ok=True)

        if num_imagens < limite_imagens:
            #print(f"   -> Tem menos de {limite_imagens} imagens. A aplicar transformações...")
            
            for img_path in imagens:
                try:
                    with Image.open(img_path) as img:

                        if img.mode in ("RGBA", "P"):
                            img = img.convert("RGB")
                        
                        img.save(pasta_destino / img_path.name)
                        
                        nome_base = img_path.stem
                        extensao = img_path.suffix
                        
                        # 2. Espelho horizontal
                        img.transpose(Image.FLIP_LEFT_RIGHT).save(
                            pasta_destino / f"{nome_base}_h_flip{extensao}"
                        )

                        # 3. Espelho vertical
                        img.transpose(Image.FLIP_TOP_BOTTOM).save(
                            pasta_destino / f"{nome_base}_v_flip{extensao}"
                        )
                        
                        # 4. Rotação 90° para a direita
                        img.rotate(-90, expand=True).save(
                            pasta_destino / f"{nome_base}_rot90_dir{extensao}"
                        )
                        
                        # 5. Rotação 90° para a esquerda
                        img.rotate(90, expand=True).save(
                            pasta_destino / f"{nome_base}_rot90_esq{extensao}"
                        )
                        
                except Exception as e:
                    print(f"   ⚠️ Erro ao processar o ficheiro {img_path.name}: {e}")
            
            print(f"   ✅ Concluído para '{nome_pasta}'.")
        else:
            
            for img_path in imagens:
                try:
                    with Image.open(img_path) as img:
                        if img.mode in ("RGBA", "P"):
                            img = img.convert("RGB")
                        
                        img.save(pasta_destino / img_path.name)
                except Exception as e:
                    print(f"   ⚠️ Erro ao copiar o ficheiro {img_path.name}: {e}")
                    
            print(f"   ✅ Cópia concluída para '{nome_pasta}'.")

if __name__ == "__main__":
    raiz_projeto = encontrar_raiz_projeto()
    caminho_raw = raiz_projeto / "data" / "raw"
    caminho_processed = raiz_projeto / "data" / "processed"

    extensoes_validas = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}

    imagens_raw = contagem_imagens_raw(caminho_raw, extensoes_validas)
    print(f"Lista de tuplos obtida da pasta raw:\n{imagens_raw}\n")
    print(f"\nTotal de imagens na pasta '{caminho_raw.name}': {sum(qtd for _, qtd in imagens_raw)}")

    if not caminho_processed.exists():
        processar_pastas_pequenas(imagens_raw, 1000, caminho_processed, extensoes_validas)

    imagens_processed = contagem_imagens_processed(caminho_processed, extensoes_validas)
    print(f"Lista de tuplos obtida da pasta processed:\n{imagens_processed}\n")
    print(f"\nTotal de imagens na pasta '{caminho_processed.name}': {sum(qtd for _, qtd in imagens_processed)}")