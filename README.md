# Quadro Virtual (`camQuadro.py`)

Aplicação em Python que transforma a imagem da webcam num quadro interativo controlado por visão computacional. Ao rastrear um objeto colorido em tempo real, o sistema permite desenhar no ar, apagar, redimensionar grupos de traços, aplicar filtros de vídeo e acionar ferramentas sem tocar no rato ou teclado.

---

## Funcionalidades Principais

* **Rastreamento por Cor (HSV):** Calibração instantânea com um clique sobre qualquer objeto colorido na tela, com ajuste fino opcional por barras deslizantes (*trackbars*) e persistência automática em disco.
* **Controle por Gestos (Dwell & Oclusão):**
  * **Ativar/Desativar ferramenta:** Mantenha o objeto parado por `0.7s` para começar a desenhar/agir e `1.2s` para soltar (ou simplesmente cubra e descubra o objeto com a mão).
  * **Barra superior *hands-free*:** Posicione o objeto sobre qualquer botão do topo por `0.5s` para selecioná-lo.
* **Ferramentas de Desenho e Edição:**
  * **Caneta:** 6 cores (Branco, Vermelho, Verde, Azul, Amarelo, Preto) e 3 espessuras (`4px`, `8px`, `14px`) com suavização de traço.
  * **Borracha:** Apaga segmentos de traços por proximidade, dividindo linhas contínuas dinamicamente.
  * **Mover e Tamanho:** Agrupa automaticamente traços próximos e permite arrastá-los ou redimensioná-los proporcionalmente em bloco.
  * **Histórico:** Suporte para desfazer até 50 ações e limpeza completa do quadro.
* **9 Filtros de Fundo:** `Normal`, `Cinza`, `Sépia`, `Desfoque`, `Bordas (Canny)`, `Cartoon`, `Neon` (com brilho nos traços), `Quadro branco` e `Quadro negro`.
* **Exportação e Multi-câmera:** Alternância entre webcams conectadas e gravação simultânea do vídeo composto e do desenho isolado em fundo branco (`.png`).

---

## Requisitos e Instalação

O código exige **Python 3.8+** e utiliza apenas `opencv-python` e `numpy`. Caso não estejam instalados, o próprio script executa a instalação automática via `pip` na primeira inicialização.

```bash
# Execução direta
python camQuadro.py
