import copy
import json
import math
import subprocess
import sys
import time
import traceback
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

try:
    import cv2
    import numpy as np
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "opencv-python", "numpy"])
    import cv2
    import numpy as np


LARGURA, ALTURA = 1280, 720
ALTURA_BARRA = 90
ALTURA_RODAPE = 34
JANELA = "Quadro Virtual"
JANELA_CALIBRACAO = "Calibracao"
PASTA_DADOS = Path(__file__).resolve().parent / "quadro_virtual_dados"

TEMPO_ESCONDIDO = 0.25
PARADO_ABAIXAR = 0.7
PARADO_SOLTAR = 1.2
TEMPO_BOTAO = 0.5
RECUO_BARRA = 0.5
RAIO_PARADO = 14
PASSO_TRACO = 6
RAIO_BORRACHA = 30
TOLERANCIA_SELECAO = 45
MARGEM_GRUPO = 12
AREA_MINIMA = 60
LIMITE_HISTORICO = 50

CORES = [
    ("Branco", (255, 255, 255)),
    ("Vermelho", (60, 60, 240)),
    ("Verde", (90, 210, 60)),
    ("Azul", (240, 140, 40)),
    ("Amarelo", (40, 220, 250)),
    ("Preto", (20, 20, 20)),
]
ESPESSURAS = [4, 8, 14]
COR_DESTAQUE = (0, 220, 255)


def distancia(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def escrever(img, texto, posicao, escala=0.55, cor=(255, 255, 255), espessura=1):
    cv2.putText(img, texto, posicao, cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), espessura + 2, cv2.LINE_AA)
    cv2.putText(img, texto, posicao, cv2.FONT_HERSHEY_SIMPLEX, escala, cor, espessura, cv2.LINE_AA)


def escurecer_regiao(img, x1, y1, x2, y2, opacidade=0.65):
    regiao = img[y1:y2, x1:x2]
    img[y1:y2, x1:x2] = (regiao * (1 - opacidade)).astype(np.uint8)


def ajustar_quadro(frame):
    altura, largura = frame.shape[:2]
    if (largura, altura) == (LARGURA, ALTURA):
        return frame
    alvo = LARGURA / ALTURA
    if largura / altura > alvo:
        nova = int(altura * alvo)
        inicio = (largura - nova) // 2
        frame = frame[:, inicio:inicio + nova]
    else:
        nova = int(largura / alvo)
        inicio = (altura - nova) // 2
        frame = frame[inicio:inicio + nova, :]
    return cv2.resize(frame, (LARGURA, ALTURA))


def filtro_cinza(frame):
    return cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def filtro_bordas(frame):
    cinza = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    return cv2.cvtColor(cv2.Canny(cinza, 60, 140), cv2.COLOR_GRAY2BGR)


def filtro_sepia(frame):
    matriz = np.array([[0.131, 0.534, 0.272], [0.168, 0.686, 0.349], [0.189, 0.769, 0.393]])
    return cv2.transform(frame, matriz)


def filtro_desfoque(frame):
    pequeno = cv2.resize(frame, (LARGURA // 4, ALTURA // 4))
    return cv2.resize(cv2.GaussianBlur(pequeno, (0, 0), 5), (LARGURA, ALTURA))


def filtro_cartoon(frame):
    pequeno = cv2.resize(frame, (LARGURA // 2, ALTURA // 2))
    cor = cv2.bilateralFilter(pequeno, 7, 60, 60)
    cinza = cv2.medianBlur(cv2.cvtColor(pequeno, cv2.COLOR_BGR2GRAY), 5)
    contornos = cv2.adaptiveThreshold(cinza, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 4)
    return cv2.resize(cv2.bitwise_and(cor, cor, mask=contornos), (LARGURA, ALTURA))


def filtro_neon(frame):
    return (frame * 0.35).astype(np.uint8)


def filtro_quadro_branco(frame):
    return np.full_like(frame, 245)


def filtro_quadro_negro(frame):
    fundo = np.empty_like(frame)
    fundo[:] = (45, 60, 35)
    return fundo


FILTROS = [
    ("Normal", lambda frame: frame),
    ("Cinza", filtro_cinza),
    ("Sepia", filtro_sepia),
    ("Desfoque", filtro_desfoque),
    ("Bordas", filtro_bordas),
    ("Cartoon", filtro_cartoon),
    ("Neon", filtro_neon),
    ("Quadro branco", filtro_quadro_branco),
    ("Quadro negro", filtro_quadro_negro),
]


@dataclass
class Traco:
    pontos: list
    cor: tuple
    espessura: int

    def caixa(self):
        xs = [p[0] for p in self.pontos]
        ys = [p[1] for p in self.pontos]
        return min(xs), min(ys), max(xs), max(ys)


@dataclass
class Botao:
    rotulo: str
    x1: int
    x2: int
    acao: Callable
    cor: Optional[tuple] = None
    espessura: Optional[int] = None
    ferramenta: Optional[str] = None


class Rastreador:
    CHAVES = [("H min", "hmin", 179), ("H max", "hmax", 179), ("S min", "smin", 255),
              ("S max", "smax", 255), ("V min", "vmin", 255), ("V max", "vmax", 255)]

    def __init__(self):
        self.faixa = {"hmin": 100, "hmax": 130, "smin": 120, "smax": 255, "vmin": 70, "vmax": 255}
        self.calibrado = False
        self.mascara = None
        self.posicao = None
        self.carregar()

    def carregar(self):
        try:
            self.faixa.update(json.loads((PASTA_DADOS / "calibracao.json").read_text()))
            self.calibrado = True
        except (OSError, ValueError):
            pass

    def salvar(self):
        if self.calibrado:
            PASTA_DADOS.mkdir(exist_ok=True)
            (PASTA_DADOS / "calibracao.json").write_text(json.dumps(self.faixa))

    def calibrar(self, frame, x, y):
        raio = 8
        recorte = frame[max(y - raio, 0):y + raio + 1, max(x - raio, 0):x + raio + 1]
        hsv = cv2.cvtColor(recorte, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float64)
        angulos = hsv[:, 0] * 2 * np.pi / 180
        matiz = (math.atan2(np.sin(angulos).mean(), np.cos(angulos).mean()) * 180 / (2 * np.pi)) % 180
        saturacao = float(np.median(hsv[:, 1]))
        valor = float(np.median(hsv[:, 2]))
        self.faixa = {
            "hmin": int(matiz - 12) % 180,
            "hmax": int(matiz + 12) % 180,
            "smin": int(max(saturacao - 70, 40)),
            "smax": 255,
            "vmin": int(max(valor - 80, 40)),
            "vmax": 255,
        }
        self.calibrado = True
        self.posicao = None
        self.salvar()
        return saturacao

    def criar_mascara(self, frame):
        pequeno = cv2.resize(frame, (LARGURA // 2, ALTURA // 2))
        hsv = cv2.cvtColor(cv2.GaussianBlur(pequeno, (5, 5), 0), cv2.COLOR_BGR2HSV)
        f = self.faixa
        baixo = np.array([f["hmin"], f["smin"], f["vmin"]], dtype=np.uint8)
        alto = np.array([f["hmax"], f["smax"], f["vmax"]], dtype=np.uint8)
        if f["hmin"] <= f["hmax"]:
            mascara = cv2.inRange(hsv, baixo, alto)
        else:
            parte1 = cv2.inRange(hsv, baixo, np.array([179, f["smax"], f["vmax"]], dtype=np.uint8))
            parte2 = cv2.inRange(hsv, np.array([0, f["smin"], f["vmin"]], dtype=np.uint8), alto)
            mascara = cv2.bitwise_or(parte1, parte2)
        nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, nucleo)
        return cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, nucleo)

    def localizar(self, frame):
        self.mascara = self.criar_mascara(frame)
        contornos, _ = cv2.findContours(self.mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        validos = [c for c in contornos if cv2.contourArea(c) >= AREA_MINIMA]
        if not validos:
            self.posicao = None
            return None
        momentos = cv2.moments(max(validos, key=cv2.contourArea))
        if momentos["m00"] == 0:
            self.posicao = None
            return None
        medido = (2 * momentos["m10"] / momentos["m00"], 2 * momentos["m01"] / momentos["m00"])
        if self.posicao is None:
            self.posicao = medido
        else:
            alfa = min(max(distancia(medido, self.posicao) / 60, 0.35), 0.9)
            self.posicao = (self.posicao[0] + alfa * (medido[0] - self.posicao[0]),
                            self.posicao[1] + alfa * (medido[1] - self.posicao[1]))
        return self.posicao


class Quadro:
    def __init__(self):
        self.tracos = []
        self.historico = []
        self.cor = CORES[0][1]
        self.espessura = ESPESSURAS[1]
        self.ferramenta = "Caneta"
        self.abaixado = False
        self.mudou = False
        self.traco_atual = None
        self.tempos_atual = []
        self.grupo = []
        self.originais = []
        self.centro = None
        self.distancia_inicial = 1.0
        self.ultimo = None

    def guardar(self):
        self.historico.append(copy.deepcopy(self.tracos))
        del self.historico[:-LIMITE_HISTORICO]

    def desfazer(self):
        self.soltar(0)
        if not self.historico:
            return False
        self.tracos = self.historico.pop()
        return True

    def limpar(self):
        self.soltar(0)
        if self.tracos:
            self.guardar()
            self.tracos = []

    def traco_em(self, ponto):
        melhor, menor = None, TOLERANCIA_SELECAO
        for traco in self.tracos:
            for p in traco.pontos:
                d = distancia(p, ponto)
                if d < menor:
                    melhor, menor = traco, d
        if melhor is not None:
            return melhor
        for traco in reversed(self.tracos):
            x1, y1, x2, y2 = traco.caixa()
            if x1 <= ponto[0] <= x2 and y1 <= ponto[1] <= y2:
                return traco
        return None

    def grupo_de(self, inicial):
        grupo = [inicial]
        restantes = [t for t in self.tracos if t is not inicial]
        indice = 0
        while indice < len(grupo):
            a = grupo[indice].caixa()
            indice += 1
            proximos = []
            for traco in restantes:
                b = traco.caixa()
                separados = (a[2] + MARGEM_GRUPO < b[0] or b[2] + MARGEM_GRUPO < a[0]
                             or a[3] + MARGEM_GRUPO < b[1] or b[3] + MARGEM_GRUPO < a[1])
                (proximos if separados else grupo).append(traco)
            restantes = proximos
        return grupo

    def grupo_em(self, ponto):
        traco = self.traco_em(ponto)
        return self.grupo_de(traco) if traco is not None else []

    @staticmethod
    def caixa_do_grupo(grupo):
        caixas = [t.caixa() for t in grupo]
        return (min(c[0] for c in caixas), min(c[1] for c in caixas),
                max(c[2] for c in caixas), max(c[3] for c in caixas))

    def abaixar(self, ponto, agora):
        if self.abaixado:
            return True
        if self.ferramenta == "Caneta":
            self.guardar()
            self.traco_atual = Traco([ponto], self.cor, self.espessura)
            self.tempos_atual = [agora]
            self.tracos.append(self.traco_atual)
        elif self.ferramenta == "Borracha":
            self.guardar()
            self.mudou = False
            self.apagar(ponto)
        else:
            grupo = self.grupo_em(ponto)
            if not grupo:
                return False
            self.guardar()
            self.mudou = False
            self.grupo = grupo
            self.originais = copy.deepcopy(grupo)
            x1, y1, x2, y2 = self.caixa_do_grupo(grupo)
            self.centro = ((x1 + x2) / 2, (y1 + y2) / 2)
            self.distancia_inicial = max(distancia(ponto, self.centro), 40.0)
        self.abaixado = True
        self.ultimo = ponto
        return True

    def continuar(self, ponto, agora):
        if self.ferramenta == "Caneta":
            self.estender_traco(ponto, agora)
        elif self.ferramenta == "Borracha":
            passos = int(distancia(ponto, self.ultimo) // (RAIO_BORRACHA / 2)) + 1
            for i in range(1, passos + 1):
                fracao = i / passos
                self.apagar((self.ultimo[0] + fracao * (ponto[0] - self.ultimo[0]),
                             self.ultimo[1] + fracao * (ponto[1] - self.ultimo[1])))
        elif self.ferramenta == "Mover":
            dx, dy = ponto[0] - self.ultimo[0], ponto[1] - self.ultimo[1]
            for traco in self.grupo:
                traco.pontos = [(p[0] + dx, p[1] + dy) for p in traco.pontos]
            self.mudou = self.mudou or dx != 0 or dy != 0
        elif self.ferramenta == "Tamanho":
            escala = max(distancia(ponto, self.centro) / self.distancia_inicial, 0.15)
            cx, cy = self.centro
            for traco, original in zip(self.grupo, self.originais):
                traco.pontos = [(cx + (p[0] - cx) * escala, cy + (p[1] - cy) * escala) for p in original.pontos]
                traco.espessura = max(1, round(original.espessura * escala))
            self.mudou = True
        self.ultimo = ponto

    def estender_traco(self, ponto, agora):
        anterior = self.traco_atual.pontos[-1]
        d = distancia(anterior, ponto)
        if d < 2:
            return
        passos = int(d // PASSO_TRACO) + 1
        for i in range(1, passos + 1):
            fracao = i / passos
            self.traco_atual.pontos.append((anterior[0] + fracao * (ponto[0] - anterior[0]),
                                            anterior[1] + fracao * (ponto[1] - anterior[1])))
            self.tempos_atual.append(agora)

    def apagar(self, ponto):
        novos = []
        for traco in self.tracos:
            raio = RAIO_BORRACHA + traco.espessura / 2
            x1, y1, x2, y2 = traco.caixa()
            if ponto[0] < x1 - raio or ponto[0] > x2 + raio or ponto[1] < y1 - raio or ponto[1] > y2 + raio:
                novos.append(traco)
                continue
            partes, pedaco = [], []
            for p in traco.pontos:
                if distancia(p, ponto) > raio:
                    pedaco.append(p)
                elif pedaco:
                    partes.append(pedaco)
                    pedaco = []
            if pedaco:
                partes.append(pedaco)
            if len(partes) == 1 and len(partes[0]) == len(traco.pontos):
                novos.append(traco)
                continue
            self.mudou = True
            novos.extend(Traco(parte, traco.cor, traco.espessura) for parte in partes if len(parte) >= 2)
        self.tracos = novos

    def soltar(self, agora, recuar=False):
        if not self.abaixado:
            return
        if self.ferramenta == "Caneta":
            traco = self.traco_atual
            if recuar:
                limite = agora - RECUO_BARRA
                traco.pontos = [p for p, t in zip(traco.pontos, self.tempos_atual) if t < limite]
            if len(traco.pontos) < 2:
                self.tracos.remove(traco)
                self.historico.pop()
            self.traco_atual = None
        elif not self.mudou:
            self.historico.pop()
        self.abaixado = False
        self.grupo = []
        self.originais = []


def desenhar_tracos(img, tracos):
    for traco in tracos:
        pontos = np.array(traco.pontos, dtype=np.float32).round().astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pontos], False, traco.cor, traco.espessura, cv2.LINE_AA)


class Aplicativo:
    def __init__(self, cameras=None):
        self.cameras = cameras or [0]
        self.pos_camera = 0
        self.pedido_troca_camera = False
        self.quadro = Quadro()
        self.rastreador = Rastreador()
        self.indice_filtro = 0
        self.agora = 0.0
        self.frame_limpo = None
        self.ponteiro = None
        self.visto_em = None
        self.escondido = False
        self.trajeto = deque()
        self.gatilho = None
        self.progresso = 0.0
        self.botao_foco = None
        self.tempo_foco = 0.0
        self.botao_ja_acionado = False
        self.mensagem = ""
        self.mensagem_ate = 0.0
        self.mostrar_mascara = False
        self.calibracao_aberta = False
        self.botoes = self.criar_botoes()

    def criar_botoes(self):
        botoes = []
        x = 8
        for nome, cor in CORES:
            botoes.append(Botao("", x, x + 44, lambda c=cor, n=nome: self.escolher_cor(c, n), cor=cor))
            x += 48
        x += 8
        for valor in ESPESSURAS:
            botoes.append(Botao("", x, x + 44, lambda v=valor: self.escolher_espessura(v), espessura=valor))
            x += 48
        x += 8
        for nome in ["Caneta", "Borracha", "Mover", "Tamanho"]:
            botoes.append(Botao(nome, x, x + 84, lambda n=nome: self.escolher_ferramenta(n), ferramenta=nome))
            x += 88
        x += 8
        for nome, acao in [("Desfazer", self.desfazer), ("Limpar", self.limpar),
                           ("Filtro", self.proximo_filtro), ("Salvar", self.salvar),
                           ("Camera", self.pedir_troca_camera)]:
            botoes.append(Botao(nome, x, x + 80, acao))
            x += 84
        return botoes

    def pedir_troca_camera(self):
        self.pedido_troca_camera = True

    def avisar(self, texto):
        self.mensagem = texto
        self.mensagem_ate = self.agora + 2.5

    def escolher_cor(self, cor, nome):
        self.quadro.cor = cor
        self.quadro.ferramenta = "Caneta"
        self.avisar(f"Cor: {nome}")

    def escolher_espessura(self, valor):
        self.quadro.espessura = valor
        self.quadro.ferramenta = "Caneta"
        self.avisar(f"Espessura: {valor}")

    def escolher_ferramenta(self, nome):
        self.quadro.ferramenta = nome
        self.avisar(f"Ferramenta: {nome}")

    def desfazer(self):
        self.avisar("Desfeito" if self.quadro.desfazer() else "Nada para desfazer")

    def limpar(self):
        self.quadro.limpar()
        self.avisar("Quadro limpo")

    def proximo_filtro(self):
        self.indice_filtro = (self.indice_filtro + 1) % len(FILTROS)
        self.avisar(f"Filtro: {FILTROS[self.indice_filtro][0]}")

    def salvar(self):
        if self.frame_limpo is None:
            return
        PASTA_DADOS.mkdir(exist_ok=True)
        carimbo = time.strftime("%Y%m%d_%H%M%S")
        fundo_branco = np.full((ALTURA, LARGURA, 3), 255, dtype=np.uint8)
        desenhar_tracos(fundo_branco, self.quadro.tracos)
        for sufixo, imagem in [("video", self.compor(self.frame_limpo)), ("quadro", fundo_branco)]:
            ok, dados = cv2.imencode(".png", imagem)
            if ok:
                dados.tofile(str(PASTA_DADOS / f"{carimbo}_{sufixo}.png"))
        self.avisar(f"Salvo em {PASTA_DADOS.name}")

    def calibrar_em(self, x, y):
        if self.frame_limpo is None:
            return
        saturacao = self.rastreador.calibrar(self.frame_limpo, x, y)
        self.sincronizar_barras()
        self.escondido = False
        if saturacao < 60:
            self.avisar("Cor fraca: prefira um objeto bem colorido")
        else:
            self.avisar("Objeto calibrado")

    def ao_clicar(self, evento, x, y, _flags, _parametro):
        if evento != cv2.EVENT_LBUTTONDOWN:
            return
        if y < ALTURA_BARRA:
            for botao in self.botoes:
                if botao.x1 <= x <= botao.x2:
                    botao.acao()
                    return
        else:
            self.calibrar_em(x, y)

    def alternar_calibracao(self):
        if self.calibracao_aberta:
            cv2.destroyWindow(JANELA_CALIBRACAO)
            self.calibracao_aberta = False
            self.rastreador.salvar()
            return
        cv2.namedWindow(JANELA_CALIBRACAO, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(JANELA_CALIBRACAO, 480, 520)
        for rotulo, chave, maximo in Rastreador.CHAVES:
            cv2.createTrackbar(rotulo, JANELA_CALIBRACAO, self.rastreador.faixa[chave], maximo, lambda _v: None)
        self.calibracao_aberta = True

    def sincronizar_barras(self):
        if self.calibracao_aberta:
            for rotulo, chave, _maximo in Rastreador.CHAVES:
                cv2.setTrackbarPos(rotulo, JANELA_CALIBRACAO, self.rastreador.faixa[chave])

    def atualizar_calibracao(self):
        if not self.calibracao_aberta:
            return
        if cv2.getWindowProperty(JANELA_CALIBRACAO, cv2.WND_PROP_VISIBLE) < 1:
            self.calibracao_aberta = False
            self.rastreador.salvar()
            return
        for rotulo, chave, _maximo in Rastreador.CHAVES:
            self.rastreador.faixa[chave] = cv2.getTrackbarPos(rotulo, JANELA_CALIBRACAO)
        if self.rastreador.mascara is not None:
            cv2.imshow(JANELA_CALIBRACAO, self.rastreador.mascara)

    def tratar_tecla(self, tecla):
        if tecla == 255:
            return
        letra = chr(tecla).lower()
        if letra == "c":
            self.alternar_calibracao()
        elif letra == "m":
            self.mostrar_mascara = not self.mostrar_mascara
        elif letra == "z":
            self.desfazer()
        elif letra == "l":
            self.limpar()
        elif letra == "s":
            self.salvar()
        elif letra == "f":
            self.proximo_filtro()
        elif letra == "v":
            self.pedir_troca_camera()
        elif letra == " " and self.ponteiro is not None:
            if self.quadro.abaixado:
                self.quadro.soltar(self.agora)
            elif self.ponteiro[1] >= ALTURA_BARRA:
                self.quadro.abaixar(self.ponteiro, self.agora)

    def segundos_parado(self, ponto):
        self.trajeto.append((self.agora, ponto))
        while self.agora - self.trajeto[0][0] > 2.0:
            self.trajeto.popleft()
        if self.gatilho is not None and distancia(self.gatilho, ponto) > RAIO_PARADO:
            self.gatilho = None
        inicio = self.agora
        for instante, posicao in reversed(self.trajeto):
            if distancia(posicao, ponto) > RAIO_PARADO:
                break
            inicio = instante
        return self.agora - inicio

    def marcar_gatilho(self, ponto):
        self.gatilho = ponto
        self.trajeto.clear()

    def atualizar_gesto(self, ponto):
        self.progresso = 0.0
        quadro = self.quadro
        if ponto is None:
            if self.visto_em is not None and self.agora - self.visto_em > TEMPO_ESCONDIDO:
                quadro.soltar(self.agora)
                self.escondido = True
                self.ponteiro = None
                self.trajeto.clear()
                self.gatilho = None
                self.botao_foco = None
            return
        reapareceu = self.escondido
        self.escondido = False
        self.visto_em = self.agora
        self.ponteiro = ponto
        parado = self.segundos_parado(ponto)

        if ponto[1] < ALTURA_BARRA:
            quadro.soltar(self.agora, recuar=True)
            self.gatilho = None
            self.atualizar_barra(ponto)
            return
        self.botao_foco = None
        self.botao_ja_acionado = False

        if quadro.abaixado:
            quadro.continuar(ponto, self.agora)
            if parado >= PARADO_SOLTAR:
                quadro.soltar(self.agora)
                self.marcar_gatilho(ponto)
            elif parado > 0.35:
                self.progresso = parado / PARADO_SOLTAR
            return
        if reapareceu:
            quadro.abaixar(ponto, self.agora)
            self.marcar_gatilho(ponto)
            return
        if self.gatilho is not None:
            return
        if parado >= PARADO_ABAIXAR:
            quadro.abaixar(ponto, self.agora)
            self.marcar_gatilho(ponto)
        elif parado > 0.15:
            self.progresso = parado / PARADO_ABAIXAR

    def atualizar_barra(self, ponto):
        alvo = next((b for b in self.botoes if b.x1 <= ponto[0] <= b.x2), None)
        if alvo is not self.botao_foco:
            self.botao_foco = alvo
            self.tempo_foco = self.agora
            self.botao_ja_acionado = False
        if alvo is not None and not self.botao_ja_acionado and self.agora - self.tempo_foco >= TEMPO_BOTAO:
            alvo.acao()
            self.botao_ja_acionado = True

    def compor(self, frame):
        nome, filtro = FILTROS[self.indice_filtro]
        saida = filtro(frame).copy()
        if nome == "Neon" and self.quadro.tracos:
            camada = np.zeros((ALTURA // 2, LARGURA // 2, 3), dtype=np.uint8)
            metade = [Traco([(p[0] / 2, p[1] / 2) for p in t.pontos], t.cor, max(1, t.espessura))
                      for t in self.quadro.tracos]
            desenhar_tracos(camada, metade)
            brilho = cv2.resize(cv2.GaussianBlur(camada, (0, 0), 7), (LARGURA, ALTURA))
            saida = cv2.addWeighted(saida, 1.0, brilho, 2.2, 0)
        desenhar_tracos(saida, self.quadro.tracos)
        return saida

    def desenhar_barra(self, img):
        escurecer_regiao(img, 0, 0, LARGURA, ALTURA_BARRA)
        topo, base = 12, ALTURA_BARRA - 12
        for botao in self.botoes:
            ativo = (botao.cor == self.quadro.cor if botao.cor is not None
                     else botao.espessura == self.quadro.espessura if botao.espessura is not None
                     else botao.ferramenta == self.quadro.ferramenta if botao.ferramenta is not None
                     else False)
            if botao.cor is not None:
                cv2.rectangle(img, (botao.x1, topo), (botao.x2, base), botao.cor, -1)
            elif botao.espessura is not None:
                meio = (topo + base) // 2
                cv2.line(img, (botao.x1 + 10, meio), (botao.x2 - 10, meio), (235, 235, 235), botao.espessura, cv2.LINE_AA)
            else:
                (largura_texto, _), _ = cv2.getTextSize(botao.rotulo, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                centro_x = (botao.x1 + botao.x2 - largura_texto) // 2
                escrever(img, botao.rotulo, (centro_x, (topo + base) // 2 + 6), 0.5)
            cv2.rectangle(img, (botao.x1, topo), (botao.x2, base),
                          COR_DESTAQUE if ativo else (120, 120, 120), 3 if ativo else 1, cv2.LINE_AA)
            if botao is self.botao_foco and not self.botao_ja_acionado:
                fracao = min((self.agora - self.tempo_foco) / TEMPO_BOTAO, 1.0)
                cv2.rectangle(img, (botao.x1, base + 3), (botao.x1 + int((botao.x2 - botao.x1) * fracao), base + 9),
                              COR_DESTAQUE, -1)

    def desenhar_selecao(self, img):
        quadro = self.quadro
        grupo = quadro.grupo
        if not grupo and quadro.ferramenta in ("Mover", "Tamanho") and self.ponteiro is not None:
            grupo = quadro.grupo_em(self.ponteiro) if self.ponteiro[1] >= ALTURA_BARRA else []
        if not grupo:
            return
        x1, y1, x2, y2 = (int(v) for v in quadro.caixa_do_grupo(grupo))
        cv2.rectangle(img, (x1 - 10, y1 - 10), (x2 + 10, y2 + 10), COR_DESTAQUE, 3 if quadro.grupo else 1, cv2.LINE_AA)

    def desenhar_ponteiro(self, img):
        if self.ponteiro is None:
            return
        quadro = self.quadro
        centro = (int(self.ponteiro[0]), int(self.ponteiro[1]))
        cor = quadro.cor if quadro.ferramenta == "Caneta" else (255, 255, 255)
        raio = RAIO_BORRACHA if quadro.ferramenta == "Borracha" else 14
        if quadro.abaixado and quadro.ferramenta != "Borracha":
            cv2.circle(img, centro, 8, cor, -1, cv2.LINE_AA)
        cv2.circle(img, centro, raio, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(img, centro, raio, cor, 2, cv2.LINE_AA)
        if self.progresso > 0:
            cv2.ellipse(img, centro, (raio + 8, raio + 8), -90, 0, int(360 * min(self.progresso, 1.0)),
                        COR_DESTAQUE, 4, cv2.LINE_AA)

    def desenhar_rodape(self, img):
        escurecer_regiao(img, 0, ALTURA - ALTURA_RODAPE, LARGURA, ALTURA)
        y = ALTURA - 11
        quadro = self.quadro
        if not self.rastreador.calibrado:
            situacao = "Clique no objeto colorido na imagem para comecar"
        elif self.ponteiro is None:
            situacao = "Objeto oculto: mova a mao e descubra para desenhar | se nao detectar, clique nele"
        elif quadro.abaixado:
            situacao = "ATIVO: cubra o objeto ou pare 1s para soltar"
        else:
            situacao = "SOLTO: pare 0.7s (ou cubra e descubra o objeto) para ativar"
        escrever(img, f"{quadro.ferramenta} | Filtro: {FILTROS[self.indice_filtro][0]} | {situacao}", (12, y), 0.52)
        ajuda = "C calibrar  M mascara  Q sair"
        (largura_texto, _), _ = cv2.getTextSize(ajuda, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        escrever(img, ajuda, (LARGURA - largura_texto - 12, y), 0.48, (200, 200, 200))
        if self.agora < self.mensagem_ate:
            (largura_texto, _), _ = cv2.getTextSize(self.mensagem, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            escrever(img, self.mensagem, ((LARGURA - largura_texto) // 2, ALTURA_BARRA + 44), 0.9, COR_DESTAQUE, 2)
        if not self.rastreador.calibrado:
            texto = "Segure um objeto colorido e clique nele"
            (largura_texto, _), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)
            escrever(img, texto, ((LARGURA - largura_texto) // 2, ALTURA // 2), 1.1, COR_DESTAQUE, 2)

    def desenhar_mascara(self, img):
        if not self.mostrar_mascara or self.rastreador.mascara is None:
            return
        largura, altura = 320, 180
        miniatura = cv2.cvtColor(cv2.resize(self.rastreador.mascara, (largura, altura)), cv2.COLOR_GRAY2BGR)
        x, y = LARGURA - largura - 10, ALTURA - ALTURA_RODAPE - altura - 10
        img[y:y + altura, x:x + largura] = miniatura
        cv2.rectangle(img, (x, y), (x + largura, y + altura), COR_DESTAQUE, 2)

    def processar(self, frame_bruto, agora):
        self.agora = agora
        frame = cv2.flip(ajustar_quadro(frame_bruto), 1)
        self.frame_limpo = frame
        self.atualizar_calibracao()
        ponto = self.rastreador.localizar(frame) if self.rastreador.calibrado else None
        self.atualizar_gesto(ponto)
        saida = self.compor(frame)
        self.desenhar_selecao(saida)
        self.desenhar_barra(saida)
        self.desenhar_mascara(saida)
        self.desenhar_ponteiro(saida)
        self.desenhar_rodape(saida)
        return saida


def abrir_indice(indice):
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    camera = cv2.VideoCapture(indice, backend)
    if camera.isOpened():
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, LARGURA)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTURA)
        ok, _ = camera.read()
        if ok:
            return camera
    camera.release()
    return None


def listar_cameras(maximo=6):
    encontradas = []
    for indice in range(maximo):
        camera = abrir_indice(indice)
        if camera is not None:
            encontradas.append(indice)
            camera.release()
    return encontradas


def trocar_camera(camera, app):
    total = len(app.cameras)
    if total < 2:
        app.avisar("Apenas uma camera encontrada")
        return camera
    for passo in range(1, total):
        pos = (app.pos_camera + passo) % total
        nova = abrir_indice(app.cameras[pos])
        if nova is not None:
            camera.release()
            app.quadro.soltar(app.agora)
            app.rastreador.posicao = None
            app.ponteiro = None
            app.visto_em = None
            app.trajeto.clear()
            app.gatilho = None
            app.pos_camera = pos
            app.avisar(f"Camera {app.cameras[pos]} ({pos + 1}/{total})")
            return nova
    app.avisar("Nao foi possivel trocar de camera")
    return camera


def executar():
    cameras = listar_cameras()
    if not cameras:
        raise RuntimeError("Nenhuma webcam encontrada ou ela esta em uso por outro programa.")
    camera = abrir_indice(cameras[0])
    if camera is None:
        raise RuntimeError("Nao foi possivel abrir a webcam.")
    app = Aplicativo(cameras)
    cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(JANELA, LARGURA, ALTURA)
    cv2.setMouseCallback(JANELA, app.ao_clicar)
    try:
        while True:
            if app.pedido_troca_camera:
                app.pedido_troca_camera = False
                camera = trocar_camera(camera, app)
            ok, frame = camera.read()
            if not ok:
                break
            cv2.imshow(JANELA, app.processar(frame, time.monotonic()))
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:
                break
            app.tratar_tecla(tecla)
    finally:
        app.rastreador.salvar()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        executar()
    except Exception:
        traceback.print_exc()
        input("\nPressione Enter para fechar...")