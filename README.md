# Segmentação de Objetos por Cor em Ambientes Controlados

Trabalho final da disciplina de **Visão Computacional**, com o objetivo de identificar, isolar e localizar objetos de uma cor específica em cenas com iluminação controlada utilizando técnicas clássicas de processamento digital de imagens.

---

## 📋 Objetivo
Desenvolver uma aplicação em Python capaz de segmentar objetos por faixa de cor no espaço **HSV**, eliminar ruídos por meio de **morfologia matemática** e extrair a posição geométrica (caixa delimitadora e centroide) de cada alvo detectado.

---

## 🛠️ Bibliotecas e Algoritmos Utilizados

### Bibliotecas
* **Python 3.10+**
* **OpenCV (`opencv-python`)**: leitura de imagens, suavização gaussiana, conversão de espaço de cor, operações morfológicas, extração de contornos e desenho das anotações.
* **NumPy (`numpy`)**: manipulação matricial e implementação manual da limiarização HSV e do cálculo de centroide.

### Técnicas e Algoritmos
1. **Pré-processamento:** filtro Gaussiano (`GaussianBlur` 5×5) para suavização de ruídos de alta frequência.
2. **Espaço de Cor HSV:** conversão de BGR para HSV (`cvtColor`), separando matiz (*Hue*), saturação (*Saturation*) e brilho (*Value*).
3. **Segmentação por Limiarização (`mask_hsv`):** criação manual de máscara binária via filtragem por intervalos `lower_hsv` e `upper_hsv` (implementada em `src/utils.py`).
4. **Morfologia Matemática:** abertura (`MORPH_OPEN`) para remover ruídos externos e fechamento (`MORPH_CLOSE`) para preencher falhas internas na máscara.
5. **Análise de Contornos e Geometria:** detecção de contornos externos (`findContours`), cálculo de caixa delimitadora (`boundingRect`) e cálculo do centroide por momentos da imagem (cv2.moments, em center_shape no src/utils.py).

---

## ▶️ Como Executar

1. Certifique-se de estar na pasta raiz do projeto (`trabalho-final/`) com o ambiente virtual ativo e as dependências instaladas (`pip install -r requirements.txt`).
2. Confirme que a imagem de teste está salva em `dados/exemplo_2.jpg` (ou altere o caminho em `cv2.imread(...)` dentro de `src/main.py`).
3. Execute o script principal passando `src` no `PYTHONPATH` para que os módulos `mask_hsv` e `center_shape` de `src/utils.py` sejam importados corretamente:

```bash
PYTHONPATH=src python src/main.py
---
Serão abertas duas janelas: a imagem original com as detecções (caixa, centroide e contagem) e a máscara HSV após a morfologia.

## 📁 Estrutura do Projeto

```text
trabalho-final/
├── README.md
├── requirements.txt
├── src/
│   ├── main.py
│   └── utils.py
├── dados/
│   └── exemplo_2.jpg
├── resultados/
│   └── (saídas geradas pela aplicação)
└── apresentacao/
    └── link_ou_arquivo_do_video
