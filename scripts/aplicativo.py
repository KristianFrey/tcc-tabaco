"""Aplicativo de demonstração: como o sistema funcionaria na prática, nas mãos do produtor.

No computador, o aplicativo aparece dentro de um celular desenhado, com uma legenda ao lado
explicando cada tela (para gravar o vídeo de demonstração). Aberto num celular de verdade
(opção --rede), ocupa a tela inteira e o botão "Fotografar folha" abre a câmera do aparelho.

Telas: início (com dicas de como fotografar), galeria de fotos de exemplo, conferência da foto,
análise, resultado, histórico das análises e lista das 16 classes que o sistema conhece.

A previsão usa a configuração avaliada no TCC (a mesma de scripts/campo_prever_modelos.py):
src.previsao.preparar_foto_campo (orientação EXIF, foto em pé girada,
recorte central 3:2), 336 x 224 pixels com a normalização da ImageNet e a média das 16
probabilidades dos 5 modelos MobileNetV2 do experimento final, SEM espelhamento (TTA). O
aplicativo mostra sempre a classe mais provável e as probabilidades das mais prováveis: não há
limiar de confiança (definir um limiar com dados fica como trabalho futuro). As fotos enviadas
ficam só na memória; o histórico fica guardado no navegador do aparelho.

Envio da foto: só JPG ou PNG, até 10 MB. Foto JPG ou PNG de até 1,5 MB (todas as fotos de campo
do TCC) vai sem alteração e dá exatamente o resultado da avaliação. Foto mais pesada, como a da
câmera do celular, é reduzida no navegador para no máximo 1280 pixels no lado maior (JPEG,
qualidade 0,85), com a orientação certa, para o envio pelo 4G ser rápido.

O aplicativo pode ser instalado na tela inicial do celular (manifest e ícones, sem guardar
cópia offline).

Uso:
    python scripts/aplicativo.py                 só neste computador (http://127.0.0.1:8020)
    python scripts/aplicativo.py --rede          também no celular, pela mesma rede Wi-Fi
    python scripts/aplicativo.py --porta 8021 --sem-navegador
    python scripts/aplicativo.py --servidor      dentro do contêiner Docker, atrás do Nginx
Teclas no computador: L mostra ou esconde a legenda; Home volta ao início.
"""
import argparse
import base64
import io
import json
import socket
import sys
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import interface  # noqa: E402  (carga dos modelos e fotos de exemplo)
from src.classe import CLASSES_CURTO, GRUPO_DA_CLASSE, GRUPOS_TABELA1  # noqa: E402
from src.config import IMG_EXTS, TLA_RAW_DIR  # noqa: E402
from src.previsao import media_softmax, preparar_foto_campo  # noqa: E402

NOME_APP = "Folhas de tabaco"
VERDE = "#2f7d43"  # cor do aplicativo (barra do topo, botões e ícone)
FUNDO = "#f3f6f1"
TAMANHO_MAXIMO = 10 * 1024 * 1024  # 10 MB por foto
_miniaturas: dict[str, bytes] = {}


def jpg_ou_png(dados: bytes) -> bool:
    """Confere pelos primeiros bytes do arquivo (e não pelo nome) se é uma foto JPG ou PNG."""
    return dados.startswith(b"\xff\xd8\xff") or dados.startswith(b"\x89PNG\r\n\x1a\n")


def icone(lado: int, maskable: bool = False) -> bytes:
    """Ícone da tela inicial: a folha do aplicativo, branca, sobre o fundo verde (PNG).

    A versão maskable deixa a folha menor, porque o Android pode cortar as bordas em círculo.
    """
    chave = f"icone|{lado}|{maskable}"
    if chave not in _miniaturas:
        g = 4 * lado  # desenha 4 vezes maior e reduz no fim, para a borda ficar lisa
        img = Image.new("RGB", (g, g), VERDE)
        escala = g * (0.48 if maskable else 0.62) / 15  # a folha vai de 5 a 20 no desenho de 24

        def ponto(x: float, y: float) -> tuple[float, float]:
            return g / 2 + (x - 12.5) * escala, g / 2 + (y - 12.5) * escala

        def curva(p0, p1, p2, p3) -> list[tuple[float, float]]:  # curva de Bézier do desenho SVG
            return [tuple((1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t ** 2 * c + t ** 3 * d
                          for a, b, c, d in zip(p0, p1, p2, p3)) for t in np.linspace(0, 1, 64)]

        # mesma folha do topo do aplicativo: "M5 20c0-9 6-15 15-15 0 9-6 15-15 15z" e a nervura
        contorno = curva((5, 20), (5, 11), (11, 5), (20, 5)) + curva((20, 5), (20, 14), (14, 20), (5, 20))
        desenho = ImageDraw.Draw(img)
        desenho.polygon([ponto(x, y) for x, y in contorno], fill="white")
        espessura = 1.4 * escala
        desenho.line([ponto(6.2, 18.8), ponto(14, 11)], fill=VERDE, width=round(espessura))
        for x, y in ((6.2, 18.8), (14, 11)):  # pontas arredondadas da nervura
            cx, cy = ponto(x, y)
            desenho.ellipse([cx - espessura / 2, cy - espessura / 2, cx + espessura / 2, cy + espessura / 2], fill=VERDE)
        img = img.resize((lado, lado), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        _miniaturas[chave] = buf.getvalue()
    return _miniaturas[chave]


def manifest() -> dict:
    """Manifest para instalar na tela inicial. Sem service worker:
    o aplicativo sempre busca a versão do servidor, nada fica guardado para uso offline."""
    return {
        "name": NOME_APP,
        "short_name": NOME_APP,
        "start_url": "/",
        "scope": "/",
        "display": "standalone",
        "background_color": FUNDO,
        "theme_color": VERDE,
        "icons": [
            {"src": "/icone-192.png", "sizes": "192x192", "type": "image/png"},
            {"src": "/icone-512.png", "sizes": "512x512", "type": "image/png"},
            {"src": "/icone-512-maskable.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"},
        ],
    }


def jpeg(caminho: Path, maximo: int) -> bytes:
    """Foto reduzida (com a orientação certa), guardada na memória depois da primeira vez."""
    chave = f"{caminho}|{maximo}"
    if chave not in _miniaturas:
        with Image.open(caminho) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        img.thumbnail((maximo, maximo))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=84)
        _miniaturas[chave] = buf.getvalue()
    return _miniaturas[chave]


def exemplo_da_classe(numero: str) -> Path | None:
    """Uma foto da base TLA para ilustrar a classe (a primeira da pasta, em ordem de nome)."""
    pasta = TLA_RAW_DIR / numero
    if not pasta.is_dir():
        return None
    fotos = sorted(f for f in pasta.iterdir() if f.suffix.lower() in IMG_EXTS)
    return fotos[0] if fotos else None


def classes() -> list[dict]:
    return [{"grupo": g, "classes": [{"numero": c, "nome": CLASSES_CURTO[str(c)],
                                      "foto": exemplo_da_classe(str(c)) is not None} for c in cs]}
            for g, cs in GRUPOS_TABELA1.items()]


def prever(dados: bytes) -> dict:
    """As 5 classes mais prováveis (média dos 5 modelos, sem espelhamento) e o recorte analisado."""
    img, _, _, _ = preparar_foto_campo(io.BytesIO(dados))
    with interface._uma_analise_por_vez:
        prob = media_softmax(interface.modelos("final"), interface.TRANSFORMACAO(img).unsqueeze(0))[0].numpy()
    ordem = np.argsort(-prob)[:5] + 1  # classes 1..16, da mais para a menos provável
    return {
        "top": [{"classe": CLASSES_CURTO[str(c)], "grupo": GRUPO_DA_CLASSE[int(c)],
                 "prob": float(prob[c - 1])} for c in ordem],
        "recorte": imagem_embutida(img, (720, 480), 85),
        # cópia pequena para o histórico, feita aqui (no iPhone, refazer no navegador saía preta)
        "miniatura": imagem_embutida(img, (480, 320), 80),
    }


def imagem_embutida(img: Image.Image, maximo: tuple[int, int], qualidade: int) -> str:
    """A foto reduzida, em JPEG, pronta para pôr direto na página (data URL)."""
    vista = img.copy()
    vista.thumbnail(maximo)
    buf = io.BytesIO()
    vista.save(buf, "JPEG", quality=qualidade)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def ip_na_rede() -> str:
    """Endereço deste computador na rede local (nada é enviado: o UDP só escolhe a interface)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


ICONES = {  # endereço: (lado em pixels, maskable)
    "/apple-touch-icon.png": (180, False),
    "/icone-192.png": (192, False),
    "/icone-512.png": (512, False),
    "/icone-512-maskable.png": (512, True),
}


class Pagina(interface.Pagina):
    def do_GET(self) -> None:
        caminho = unquote(urlparse(self.path).path)
        if caminho == "/":
            html = HTML.replace("{{NOME_APP}}", NOME_APP)
            self.responder_bytes(200, html.encode("utf-8"), "text/html; charset=utf-8")
        elif caminho == "/exemplos":
            self.responder_json(200, {"exemplos": interface.exemplos()})
        elif caminho == "/classes":
            self.responder_json(200, {"grupos": classes()})
        elif caminho.startswith("/miniatura/") and caminho[11:] in interface.exemplos():
            self.responder_bytes(200, jpeg(interface.PASTA_EXEMPLOS / caminho[11:], 360), "image/jpeg")
        elif caminho.startswith("/foto/") and caminho[6:] in interface.exemplos():
            self.responder_bytes(200, jpeg(interface.PASTA_EXEMPLOS / caminho[6:], 1200), "image/jpeg")
        elif caminho.startswith("/classe/") and caminho[8:] in CLASSES_CURTO and exemplo_da_classe(caminho[8:]):
            self.responder_bytes(200, jpeg(exemplo_da_classe(caminho[8:]), 640), "image/jpeg")
        elif caminho == "/manifest.webmanifest":
            self.responder_bytes(200, json.dumps(manifest(), ensure_ascii=False).encode("utf-8"),
                                 "application/manifest+json; charset=utf-8")
        elif caminho in ICONES:
            self.responder_bytes(200, icone(*ICONES[caminho]), "image/png")
        else:
            self.responder_json(404, {"erro": "Endereço não encontrado."})

    def do_POST(self) -> None:
        url = urlparse(self.path)
        if url.path != "/prever":
            self.responder_json(404, {"erro": "Endereço não encontrado."})
            return
        exemplo = parse_qs(url.query).get("exemplo", [""])[0]
        if exemplo:
            if exemplo not in interface.exemplos():
                self.responder_json(400, {"erro": "Foto de exemplo não encontrada."})
                return
            dados = (interface.PASTA_EXEMPLOS / exemplo).read_bytes()
        else:
            tamanho = self.headers.get("Content-Length", "0")
            tamanho = int(tamanho) if tamanho.isdigit() else 0
            if tamanho == 0 or tamanho > TAMANHO_MAXIMO:
                self.responder_json(400, {"erro": "Envie uma foto JPG ou PNG de até 10 MB."})
                return
            dados = self.rfile.read(tamanho)
            if not jpg_ou_png(dados):
                self.responder_json(400, {"erro": "Envie uma foto JPG ou PNG."})
                return
        try:
            self.responder_json(200, prever(dados))
        except (UnidentifiedImageError, OSError):
            self.responder_json(400, {"erro": "Não consegui abrir a foto. Tente outra foto."})


HTML = r"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#2f7d43">
<link rel="icon" type="image/png" href="/icone-192.png">
<link rel="manifest" href="/manifest.webmanifest">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="{{NOME_APP}}">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<title>{{NOME_APP}}</title>
<style>
  :root {
    --verde: #2f7d43; --verde-esc: #1f5a2f; --verde-claro: #e2f1e6; --fundo-app: #f3f6f1; --cartao: #fff;
    --texto: #1b281d; --suave: #5e6d61; --borda: #dfe6dc;
    --ambar: #a86a00; --ambar-claro: #fbf0dc; --cinza: #59616c; --cinza-claro: #eceef1;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  html, body { margin: 0; height: 100%; }
  body { font-family: "Segoe UI", system-ui, -apple-system, Roboto, sans-serif; color: var(--texto); overflow: hidden;
         background: radial-gradient(ellipse at 30% 10%, #1d3a26 0%, #0b140e 60%); }
  button { font: inherit; color: inherit; }

  /* Computador: celular desenhado no centro, legenda ao lado */
  #cenario { position: fixed; inset: 0; display: flex; align-items: center; justify-content: center; gap: 90px; }
  #legenda { width: 520px; color: #eef4ef; transition: opacity .4s; }
  #legenda.oculta { display: none; }
  #legenda .passo { color: #6fd794; font-size: 22px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; }
  #legenda h2 { font-size: 46px; line-height: 1.12; margin: 14px 0 18px; }
  #legenda p { font-size: 24px; line-height: 1.5; color: #a9bbad; margin: 0; }
  #legenda .troca { animation: legenda .6s ease both; }
  @keyframes legenda { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
  #aparelho { width: 418px; height: 872px; padding: 14px; border-radius: 62px; background: #070a08; flex: none;
              box-shadow: 0 0 0 2px #333d36, 0 0 0 9px #141a16, 0 40px 100px rgba(0,0,0,.6); transform-origin: center; }
  #tela { position: relative; width: 390px; height: 844px; border-radius: 48px; overflow: hidden; background: var(--fundo-app);
          display: flex; flex-direction: column; }
  #status { height: 46px; flex: none; display: flex; align-items: center; justify-content: space-between; padding: 6px 30px 0 34px;
            font-size: 15px; font-weight: 600; background: var(--verde); color: #fff; position: relative; }
  #status::after { content: ""; position: absolute; left: 50%; top: 10px; width: 112px; height: 30px; margin-left: -56px;
                   background: #070a08; border-radius: 20px; }
  #status svg { height: 13px; fill: #fff; }

  /* Celular de verdade: o aplicativo ocupa a tela toda */
  @media (max-width: 600px) {
    body { background: var(--fundo-app); }
    #cenario { display: block; }
    #legenda { display: none; }
    #aparelho { width: 100%; height: 100%; padding: 0; border-radius: 0; box-shadow: none; transform: none !important; }
    #tela { width: 100%; height: 100%; border-radius: 0; }
    #status { display: none; }
    #barra { padding-top: max(12px, env(safe-area-inset-top)); }
  }

  /* Estrutura do aplicativo */
  #barra { flex: none; background: var(--verde); color: #fff; padding: 8px 18px 14px; display: flex; align-items: center; gap: 10px; min-height: 58px; }
  #barra h1 { font-size: 20px; margin: 0; font-weight: 700; flex: 1; }
  #barra svg { width: 26px; height: 26px; flex: none; }
  #voltar { background: none; border: 0; padding: 4px; margin-left: -6px; cursor: pointer; display: none; color: #fff; }
  #voltar.sim { display: block; }
  #conteudo { flex: 1; overflow-y: auto; scrollbar-width: none; }
  #conteudo::-webkit-scrollbar { display: none; }
  #conteudo > div { animation: entra .35s ease both; }
  @keyframes entra { from { opacity: 0; transform: translateX(18px); } to { opacity: 1; transform: none; } }
  #navegacao { flex: none; display: flex; border-top: 1px solid var(--borda); background: #fff; padding-bottom: env(safe-area-inset-bottom); }
  #navegacao button { flex: 1; background: none; border: 0; padding: 10px 0 14px; display: flex; flex-direction: column;
                      align-items: center; gap: 3px; font-size: 12px; color: var(--suave); cursor: pointer; }
  #navegacao svg { width: 24px; height: 24px; }
  #navegacao button.ativo { color: var(--verde); font-weight: 600; }
  .pagina { padding: 18px 16px 24px; display: flex; flex-direction: column; gap: 14px; }
  .cartao { background: var(--cartao); border: 1px solid var(--borda); border-radius: 18px; padding: 16px; }
  .botao { display: flex; align-items: center; justify-content: center; gap: 10px; width: 100%; border: 0; border-radius: 16px;
           padding: 16px; font-size: 17px; font-weight: 600; cursor: pointer; }
  .botao svg { width: 24px; height: 24px; }
  .primario { background: var(--verde); color: #fff; box-shadow: 0 6px 16px rgba(47,125,67,.3); }
  .primario:active { background: var(--verde-esc); }
  .secundario { background: var(--verde-claro); color: var(--verde-esc); }
  .discreto { background: none; color: var(--verde); padding: 10px; font-size: 15px; }
  h3 { font-size: 16px; margin: 4px 0 0; }
  .suave { color: var(--suave); }

  /* Início */
  .boas-vindas { background: linear-gradient(135deg, #2f7d43, #4c9b5e); color: #fff; border-radius: 22px; padding: 22px 20px; position: relative; overflow: hidden; }
  .boas-vindas h2 { margin: 0 0 6px; font-size: 24px; line-height: 1.2; }
  .boas-vindas p { margin: 0; font-size: 15px; opacity: .92; line-height: 1.4; max-width: 250px; }
  .boas-vindas svg { position: absolute; right: -18px; bottom: -22px; width: 130px; height: 130px; opacity: .22; }
  .dicas { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .dica { background: #fff; border: 1px solid var(--borda); border-radius: 16px; padding: 12px; font-size: 13.5px; line-height: 1.35; }
  .dica b { display: block; font-size: 22px; margin-bottom: 4px; }

  /* Galeria */
  .galeria { display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; }
  .galeria button { padding: 0; border: 0; aspect-ratio: 1; cursor: pointer; background: #dde3da; border-radius: 6px; overflow: hidden; }
  .galeria img { width: 100%; height: 100%; object-fit: cover; display: block; }

  /* Foto (conferência e análise) */
  .foto-grande { position: relative; border-radius: 20px; overflow: hidden; background: #000; }
  .foto-grande img { width: 100%; display: block; max-height: 460px; object-fit: contain; }
  .varre::after { content: ""; position: absolute; left: 0; right: 0; height: 90px; top: -90px;
                  background: linear-gradient(180deg, rgba(111,215,148,0), rgba(111,215,148,.55)); border-bottom: 3px solid #6fd794;
                  animation: varre 1.5s ease-in-out infinite; }
  @keyframes varre { to { top: 100%; } }
  .analisando { text-align: center; font-size: 18px; font-weight: 600; display: flex; flex-direction: column; align-items: center; gap: 12px; }
  .pontos span { display: inline-block; width: 9px; height: 9px; margin: 0 3px; border-radius: 50%; background: var(--verde);
                 animation: pula 1s infinite; }
  .pontos span:nth-child(2) { animation-delay: .15s; } .pontos span:nth-child(3) { animation-delay: .3s; }
  @keyframes pula { 0%, 100% { opacity: .25; transform: none; } 50% { opacity: 1; transform: translateY(-5px); } }

  /* Resultado */
  .resultado { border-radius: 22px; padding: 18px; border: 2px solid; }
  .resultado { background: var(--verde-claro); border-color: #9fd0ac; }
  .selo { display: inline-flex; align-items: center; gap: 6px; font-size: 13px; font-weight: 700; padding: 4px 12px; border-radius: 999px; background: #fff; }
  .resultado .selo { color: var(--verde); }
  .resultado .grupo-da-classe { color: var(--suave); font-size: 15px; margin: -4px 0 0; }
  .foto-resultado img { max-height: 210px; width: 100%; object-fit: cover; }
  .nota { font-size: 13px; line-height: 1.4; color: var(--suave); margin: 0; text-align: center; }
  .resultado h2 { font-size: 28px; line-height: 1.15; margin: 12px 0 8px; }
  .resultado p { margin: 0; font-size: 15px; line-height: 1.45; }
  .confianca { margin-top: 14px; font-size: 13px; color: var(--suave); }
  .medidor { height: 10px; background: rgba(0,0,0,.08); border-radius: 5px; margin-top: 6px; position: relative; overflow: hidden; }
  .medidor div { height: 100%; border-radius: 5px; animation: enche 1s .3s cubic-bezier(.2,.7,.2,1) both; transform-origin: left; }
  @keyframes enche { from { transform: scaleX(0); } }
  .resultado .medidor div { background: var(--verde); }
  .linha-prob { display: grid; grid-template-columns: 1fr 52px; gap: 2px 10px; font-size: 14px; margin: 8px 0; }
  .linha-prob small { color: var(--suave); font-size: 12px; }
  .linha-prob .trilho { grid-column: 1 / -1; height: 7px; background: var(--cinza-claro); border-radius: 4px; position: relative; }
  .linha-prob .trilho div { height: 100%; border-radius: 4px; background: #8fbf9b; }
  .linha-prob.primeira .trilho div { background: var(--verde); }
  .linha-prob b { text-align: right; font-variant-numeric: tabular-nums; }

  /* Histórico */
  .item { display: flex; gap: 12px; align-items: center; background: #fff; border: 1px solid var(--borda); border-radius: 16px; padding: 10px; }
  .item img { width: 64px; height: 64px; border-radius: 12px; object-fit: cover; flex: none; }
  .item div { flex: 1; min-width: 0; }
  .item b { display: block; font-size: 15px; }
  .item small { color: var(--suave); font-size: 12.5px; }
  .ponto { width: 10px; height: 10px; border-radius: 50%; flex: none; }
  .ponto.anomalia { background: #d9971f; } .ponto.saudavel { background: var(--verde); }
  .vazio { text-align: center; color: var(--suave); padding: 50px 20px; font-size: 15px; line-height: 1.5; }
  .vazio svg { width: 56px; height: 56px; opacity: .35; display: block; margin: 0 auto 12px; }

  /* Doenças */
  .grupo-titulo { font-size: 13px; font-weight: 700; color: var(--suave); text-transform: uppercase; letter-spacing: .06em; margin: 8px 4px 0; }
  .doenca { display: flex; gap: 12px; align-items: center; background: #fff; border: 1px solid var(--borda); border-radius: 14px;
            padding: 8px; cursor: pointer; width: 100%; text-align: left; }
  .doenca img { width: 66px; height: 44px; border-radius: 8px; object-fit: cover; flex: none; background: #dde3da; }
  .doenca span { flex: 1; font-size: 15px; font-weight: 600; }
  .doenca.destaque { border-color: var(--verde); box-shadow: 0 0 0 3px var(--verde-claro); }
  .modal { position: absolute; inset: 0; background: rgba(0,0,0,.45); display: flex; align-items: flex-end; z-index: 5; animation: aparece .25s both; }
  .modal > div { background: #fff; width: 100%; border-radius: 24px 24px 0 0; padding: 20px 18px 30px; animation: sobe .3s both; }
  .modal img { width: 100%; border-radius: 14px; display: block; margin: 12px 0; }
  @keyframes aparece { from { opacity: 0; } } @keyframes sobe { from { transform: translateY(100%); } }
  .erro { color: #b03a2e; font-size: 14px; text-align: center; }
</style>
</head>
<body>
<div id="cenario">
  <div id="legenda"></div>
  <div id="aparelho"><div id="tela">
    <div id="status"><span id="hora">9:41</span>
      <span><svg viewBox="0 0 54 13"><rect x="0" y="8" width="3" height="5" rx="1"/><rect x="5" y="5" width="3" height="8" rx="1"/>
        <rect x="10" y="2" width="3" height="11" rx="1"/><rect x="15" y="0" width="3" height="13" rx="1"/>
        <rect x="26" y="1" width="23" height="11" rx="3" fill="none" stroke="#fff" stroke-width="1.5"/><rect x="28" y="3" width="16" height="7" rx="1.5"/>
        <rect x="50.5" y="4.5" width="2" height="4" rx="1"/></svg></span></div>
    <header id="barra">
      <button id="voltar" aria-label="Voltar"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M15 5l-7 7 7 7"/></svg></button>
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 20c0-9 6-15 15-15 0 9-6 15-15 15z"/><path d="M5 20L14 11"/></svg>
      <h1 id="titulo">{{NOME_APP}}</h1>
    </header>
    <main id="conteudo"></main>
    <nav id="navegacao">
      <button data-ir="inicio"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 11l9-7 9 7v9a1 1 0 0 1-1 1h-5v-6h-6v6H4a1 1 0 0 1-1-1z"/></svg>Início</button>
      <button data-ir="historico"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>Histórico</button>
      <button data-ir="doencas"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 20c0-9 6-15 15-15 0 9-6 15-15 15z"/><path d="M5 20L14 11"/></svg>Doenças</button>
    </nav>
  </div></div>
</div>
<input type="file" id="camera" accept="image/*" capture="environment" hidden>
<input type="file" id="arquivo" accept="image/*" hidden>
<script>
const MIN_ANALISE = 1800, CHAVE = "historico-folhas-v3";  // v3: miniatura feita no servidor
const conteudo = document.getElementById("conteudo");
let pilha = [], foto = null, ultimo = null, grupos = null, mostrarLegenda = true;

const ICONE = {
  camera: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="M4 7h3l2-3h6l2 3h3a1 1 0 0 1 1 1v11a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1z"/><circle cx="12" cy="13" r="4"/></svg>',
  galeria: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="2"/><path d="M21 16l-5-5-9 9"/></svg>',
  folha: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M5 20c0-9 6-15 15-15 0 9-6 15-15 15z"/><path d="M5 20L14 11"/></svg>',
  ok: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12l5 5 9-10"/></svg>',
  relogio: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
};
const pct = p => p >= 0.9995 ? ">99,9%" : p < 0.0005 ? "<0,1%" : (100 * p).toLocaleString("pt-BR", {minimumFractionDigits: 1, maximumFractionDigits: 1}) + "%";
const ehSaudavel = d => d.top[0].classe === "Saudável";
const esc = t => String(t).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const historico = () => JSON.parse(localStorage.getItem(CHAVE) || "[]");

/* ---------- Legenda ao lado do celular (só no computador) ---------- */
const LEGENDAS = {
  inicio: ["Passo 1", "O produtor abre o aplicativo", "Na lavoura, com o celular. A tela inicial lembra como tirar uma boa foto da folha."],
  galeria: ["Passo 2", "Fotografa a folha", "Tira a foto na hora ou escolhe uma foto que já está no celular."],
  previa: ["Passo 2", "Confere a foto", "Antes de enviar, dá para trocar a foto se ela ficou tremida ou longe."],
  analisando: ["Passo 3", "O aplicativo analisa a foto", "A rede neural compara a foto com o que aprendeu nas 696 fotos da base de treino."],
  resultado: ["Passo 4", "Recebe a resposta", "O aplicativo indica a classe mais provável e mostra as probabilidades das outras. É uma indicação preliminar: não substitui a avaliação de um técnico."],
  saudavel: ["Passo 4", "Recebe a resposta", "A classe mais provável é Saudável. As probabilidades das outras classes continuam à vista."],
  historico: ["Histórico", "As análises ficam guardadas", "O produtor pode mostrar as fotos e as respostas ao técnico depois."],
  doencas: ["O que o aplicativo conhece", "16 classes em 6 grupos", "15 problemas (doenças, pragas e distúrbios) e a folha saudável, com uma foto de exemplo de cada."],
};
function legenda(chave) {
  const l = LEGENDAS[chave], el = document.getElementById("legenda");
  if (!l) return;
  el.innerHTML = `<div class="troca"><div class="passo">${l[0]}</div><h2>${l[1]}</h2><p>${l[2]}</p></div>`;
}

/* ---------- Navegação entre telas ---------- */
function ir(tela, dados, empilhar = true) {
  const raiz = ["inicio", "historico", "doencas"].includes(tela);
  if (raiz) pilha = [[tela, dados]];
  else if (empilhar) pilha.push([tela, dados]);
  document.getElementById("voltar").classList.toggle("sim", !raiz && tela !== "analisando");
  document.querySelectorAll("#navegacao button").forEach(b => b.classList.toggle("ativo", b.dataset.ir === tela));
  document.getElementById("navegacao").style.display = tela === "analisando" ? "none" : "";
  conteudo.scrollTop = 0;
  conteudo.innerHTML = `<div>${TELAS[tela](dados)}</div>`;
  if (LIGAR[tela]) LIGAR[tela](dados);
  legenda(tela === "resultado" && ehSaudavel(dados) ? "saudavel" : tela);
}
function voltar() {
  if (pilha.length < 2) return ir("inicio");
  pilha.pop();
  const [tela, dados] = pilha[pilha.length - 1];
  ir(tela, dados, false);
}

const TELAS = {
  inicio: () => `<div class="pagina">
    <div class="boas-vindas"><h2>Como está a sua lavoura?</h2>
      <p>Fotografe uma folha de tabaco e veja se ela tem sinais de doença.</p>${ICONE.folha}</div>
    <button class="botao primario" id="bCamera">${ICONE.camera}Fotografar folha</button>
    <button class="botao secundario" id="bGaleria">${ICONE.galeria}Escolher da galeria</button>
    <h3>Para uma boa foto</h3>
    <div class="dicas">
      <div class="dica"><b>🔍</b>Chegue perto: uma folha só, ocupando a foto</div>
      <div class="dica"><b>🎯</b>Mostre bem a parte com mancha ou defeito</div>
      <div class="dica"><b>☀️</b>Use a luz do dia, sem sombra forte</div>
      <div class="dica"><b>✋</b>Segure firme para a foto não sair tremida</div>
    </div></div>`,
  galeria: () => `<div class="pagina">
    <button class="botao secundario" id="bArquivo">${ICONE.galeria}Abrir fotos do aparelho</button>
    <h3>Fotos da lavoura</h3>
    <div class="galeria" id="grade"></div></div>`,
  previa: f => `<div class="pagina">
    <div class="foto-grande"><img src="${f.url}" alt="Foto escolhida"></div>
    <p class="suave" style="margin:0;font-size:14px;text-align:center">A folha aparece bem na foto?</p>
    <button class="botao primario" id="bAnalisar">${ICONE.folha}Analisar folha</button>
    <button class="botao discreto" id="bOutra">Escolher outra foto</button></div>`,
  analisando: f => `<div class="pagina" style="padding-top:28px">
    <div class="foto-grande varre"><img src="${f.url}" alt=""></div>
    <div class="analisando">Analisando a folha<div class="pontos"><span></span><span></span><span></span></div></div>
    <div id="msg"></div></div>`,
  resultado: d => {
    const p = d.top[0], saudavel = ehSaudavel(d);
    return `<div class="pagina">
      <div class="foto-grande foto-resultado"><img src="${d.recorte}" alt=""></div>
      <div class="resultado">
        <span class="selo">${ICONE.ok}${saudavel ? "Folha saudável" : "Classe indicada"}</span>
        <h2>${esc(p.classe)}</h2>
        ${saudavel ? "" : `<p class="grupo-da-classe">${esc(p.grupo)}</p>`}
        <div class="confianca">Probabilidade: ${pct(p.prob)}<div class="medidor"><div style="width:${(100 * p.prob).toFixed(1)}%"></div></div></div>
      </div>
      <div class="cartao"><h3 style="margin:0 0 4px">Classes mais prováveis</h3>
        ${d.top.map((t, i) => `<div class="linha-prob ${i ? "" : "primeira"}"><span>${esc(t.classe)}</span><b>${pct(t.prob)}</b>
          <div class="trilho"><div style="width:${(100 * t.prob).toFixed(1)}%"></div></div></div>`).join("")}
      </div>
      <p class="nota">Indicação preliminar: não substitui a avaliação de um técnico.</p>
      <button class="botao primario" id="bNova">${ICONE.camera}Analisar outra folha</button>
      ${saudavel ? "" : `<button class="botao discreto" id="bVerDoenca">Ver foto de exemplo de ${esc(p.classe)}</button>`}
    </div>`;
  },
  historico: () => {
    const h = historico();
    if (!h.length) return `<div class="vazio">${ICONE.relogio}Nenhuma análise ainda.<br>As folhas que você analisar aparecem aqui.</div>`;
    return `<div class="pagina">${h.map((x, i) => `
      <button class="item" data-i="${i}" style="cursor:pointer;text-align:left;font:inherit">
        <img src="${x.miniatura}" alt=""><div><b>${esc(x.titulo)}</b><small>${esc(x.quando)}</small></div>
        <span class="ponto ${x.nivel}"></span></button>`).join("")}
      <button class="botao discreto" id="bLimpar">Apagar histórico</button></div>`;
  },
  doencas: destaque => `<div class="pagina">
    <p class="suave" style="margin:0;font-size:14px;line-height:1.45">O aplicativo reconhece 15 problemas e a folha saudável.
      Toque em um nome para ver uma foto de exemplo.</p>
    <div id="lista">${grupos ? listaDoencas(destaque) : ""}</div></div>`,
};

function listaDoencas(destaque) {
  return grupos.map(g => `<div class="grupo-titulo">${esc(g.grupo)}</div>` + g.classes.map(c => `
    <button class="doenca ${c.nome === destaque ? "destaque" : ""}" data-n="${c.numero}" data-nome="${esc(c.nome)}" data-grupo="${esc(g.grupo)}" style="margin-top:8px">
      ${c.foto ? `<img loading="lazy" src="/classe/${c.numero}" alt="">` : "<img alt=''>"}<span>${esc(c.nome)}</span></button>`).join("")).join("");
}

const LIGAR = {
  inicio: () => {
    document.getElementById("bCamera").onclick = () => document.getElementById("camera").click();
    document.getElementById("bGaleria").onclick = () => ir("galeria");
  },
  galeria: () => {
    document.getElementById("bArquivo").onclick = () => document.getElementById("arquivo").click();
    fetch("/exemplos").then(r => r.json()).then(r => {
      const grade = document.getElementById("grade");
      if (!grade) return;
      grade.innerHTML = r.exemplos.map(n => `<button data-nome="${esc(n)}"><img loading="lazy" src="/miniatura/${encodeURIComponent(n)}" alt=""></button>`).join("");
      grade.querySelectorAll("button").forEach(b => b.onclick = () =>
        ir("previa", {exemplo: b.dataset.nome, url: "/foto/" + encodeURIComponent(b.dataset.nome)}));
    });
  },
  previa: f => {
    document.getElementById("bAnalisar").onclick = () => analisar(f);
    document.getElementById("bOutra").onclick = voltar;
  },
  resultado: d => {
    document.getElementById("bNova").onclick = () => ir("inicio");
    const ver = document.getElementById("bVerDoenca");
    if (ver) ver.onclick = () => ir("doencas", d.top[0].classe);
  },
  historico: () => {
    conteudo.querySelectorAll(".item").forEach(b => b.onclick = () => ir("resultado", historico()[+b.dataset.i].dados));
    const limpar = document.getElementById("bLimpar");
    if (limpar) limpar.onclick = () => { localStorage.removeItem(CHAVE); ir("historico"); };
  },
  doencas: destaque => {
    const preencher = () => {
      document.getElementById("lista").innerHTML = listaDoencas(destaque);
      conteudo.querySelectorAll(".doenca").forEach(b => b.onclick = () => detalhe(b.dataset));
      const alvo = conteudo.querySelector(".doenca.destaque");
      if (alvo) alvo.scrollIntoView({block: "center"});
    };
    if (grupos) preencher();
    else fetch("/classes").then(r => r.json()).then(r => { grupos = r.grupos; preencher(); });
  },
};

function detalhe(c) {
  const m = document.createElement("div");
  m.className = "modal";
  m.innerHTML = `<div><div class="grupo-titulo" style="margin:0">${esc(c.grupo)}</div>
    <h2 style="margin:6px 0 0;font-size:24px">${esc(c.nome)}</h2>
    <img src="/classe/${c.n}" alt="">
    <p class="suave" style="margin:0 0 14px;font-size:13.5px">Foto de exemplo da base usada no treino (TLA).</p>
    <button class="botao secundario">Fechar</button></div>`;
  m.onclick = e => { if (e.target === m || e.target.tagName === "BUTTON") m.remove(); };
  document.getElementById("tela").appendChild(m);
}

/* ---------- Envio: foto pesada é reduzida no próprio aparelho ---------- */
// Foto JPG ou PNG de até 1,5 MB (todas as fotos de campo do TCC) vai sem nenhuma alteração, para
// dar exatamente o resultado da avaliação. Foto mais pesada (a da câmera do celular tem de 2 a 5 MB)
// é reduzida para 1280 pixels no lado maior, em JPEG, para o envio pelo 4G ser rápido. Reduzir
// muda um pouco as probabilidades (até 5,5 pontos nas fotos de campo testadas), por isso só nesse caso.
// O navegador já desenha a foto com a orientação certa (EXIF): a cópia sai como aparece na tela.
const LADO_MAXIMO = 1280, QUALIDADE = 0.85, SEM_REDUZIR = 1.5 * 1024 * 1024;
async function fotoParaEnvio(arquivo) {
  if (["image/jpeg", "image/png"].includes(arquivo.type) && arquivo.size <= SEM_REDUZIR) return arquivo;
  const img = new Image(), url = URL.createObjectURL(arquivo);
  try {
    await new Promise((ok, falha) => { img.onload = ok; img.onerror = falha; img.src = url; });
  } catch (e) {
    return arquivo;  // o navegador não abriu a foto: o servidor responde com a mensagem de erro
  } finally {
    URL.revokeObjectURL(url);
  }
  const lado = Math.max(img.naturalWidth, img.naturalHeight);
  if (["image/jpeg", "image/png"].includes(arquivo.type) && lado <= LADO_MAXIMO) return arquivo;  // pesada, mas já pequena
  const s = Math.min(1, LADO_MAXIMO / lado), c = document.createElement("canvas");
  c.width = Math.round(img.naturalWidth * s);
  c.height = Math.round(img.naturalHeight * s);
  const ctx = c.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, c.width, c.height);
  return new Promise(ok => c.toBlob(b => ok(b || arquivo), "image/jpeg", QUALIDADE));
}

/* ---------- Análise ---------- */
async function analisar(f) {
  ir("analisando", f);
  const inicio = Date.now();
  try {
    const url = "/prever" + (f.exemplo ? "?exemplo=" + encodeURIComponent(f.exemplo) : "");
    const corpo = f.arquivo ? await fotoParaEnvio(f.arquivo) : null;
    const r = await fetch(url, {method: "POST", body: corpo});
    let d;
    try { d = await r.json(); }
    catch (e) { d = {erro: r.status === 413 ? "A foto passa de 10 MB." : "O servidor não respondeu. Tente de novo."}; }
    if (!r.ok) throw new Error(d.erro || "Não foi possível analisar a foto.");
    await new Promise(ok => setTimeout(ok, Math.max(0, MIN_ANALISE - (Date.now() - inicio))));
    guardar(d);
    pilha = [["inicio"]];
    ir("resultado", d);
  } catch (e) {
    const msg = document.getElementById("msg");
    if (msg) msg.innerHTML = `<p class="erro">${esc(e.message)}</p><button class="botao secundario" onclick="ir('inicio')">Voltar ao início</button>`;
    document.querySelector(".varre")?.classList.remove("varre");
  }
}

function guardar(d) {
  // O histórico guarda a cópia pequena que o servidor já manda, para caber no armazenamento do navegador
  const h = historico(), agora = new Date();
  h.unshift({
    miniatura: d.miniatura, nivel: ehSaudavel(d) ? "saudavel" : "anomalia",
    titulo: `${d.top[0].classe} (${pct(d.top[0].prob)})`,
    quando: agora.toLocaleDateString("pt-BR") + " às " + agora.toLocaleTimeString("pt-BR", {hour: "2-digit", minute: "2-digit"}),
    dados: {top: d.top, recorte: d.miniatura},
  });
  try { localStorage.setItem(CHAVE, JSON.stringify(h.slice(0, 15))); } catch (e) { /* armazenamento cheio: segue sem guardar */ }
}

function escolherArquivo(input) {
  const a = input.files[0];
  if (a) ir("previa", {arquivo: a, url: URL.createObjectURL(a)});
  input.value = "";
}
document.getElementById("camera").onchange = e => escolherArquivo(e.target);
document.getElementById("arquivo").onchange = e => escolherArquivo(e.target);
document.getElementById("voltar").onclick = voltar;
document.querySelectorAll("#navegacao button").forEach(b => b.onclick = () => ir(b.dataset.ir));

/* ---------- Computador: tamanho do celular, relógio e teclas ---------- */
function ajustar() {
  const s = Math.min(1.15, (innerHeight * 0.94) / 872, innerWidth < 1100 ? innerWidth / 460 : 9);
  document.getElementById("aparelho").style.transform = `scale(${s})`;
  document.getElementById("legenda").classList.toggle("oculta", !mostrarLegenda || innerWidth < 1100);
}
addEventListener("resize", ajustar); ajustar();
const relogio = () => document.getElementById("hora").textContent =
  new Date().toLocaleTimeString("pt-BR", {hour: "2-digit", minute: "2-digit"});
relogio(); setInterval(relogio, 10000);
document.addEventListener("keydown", e => {
  if (e.key.toLowerCase() === "l") { mostrarLegenda = !mostrarLegenda; ajustar(); }
  else if (e.key === "Home") ir("inicio");
});
ir("inicio");
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--porta", type=int, default=8020)
    ap.add_argument("--rede", action="store_true",
                    help="aceita conexões da rede local, para abrir o aplicativo no celular (mesmo Wi-Fi)")
    ap.add_argument("--sem-navegador", action="store_true", help="não abre o navegador sozinho")
    ap.add_argument("--servidor", action="store_true",
                    help="dentro do contêiner Docker: aceita o Nginx, que fica na frente, e não abre navegador "
                         "(a porta não é publicada fora da rede interna do Docker)")
    args = ap.parse_args()

    interface.modelos("final")  # carrega uma vez só, antes de abrir a página, para nenhuma foto esperar
    ThreadingHTTPServer.daemon_threads = True
    try:
        servidor = ThreadingHTTPServer(("0.0.0.0" if args.rede or args.servidor else "127.0.0.1", args.porta), Pagina)
    except OSError:
        sys.exit(f"A porta {args.porta} está ocupada. Tente: python scripts/aplicativo.py --porta {args.porta + 1}")
    if args.servidor:
        print(f"Aplicativo pronto na porta {args.porta} do contêiner.", flush=True)
        servidor.serve_forever()
        return
    endereco = f"http://127.0.0.1:{args.porta}"
    print(f"\nAplicativo aberto em {endereco} (Ctrl+C para fechar)")
    if args.rede:
        print(f"No celular, conectado ao mesmo Wi-Fi, abra: http://{ip_na_rede()}:{args.porta}")
        print("(Se o Windows perguntar, permita o acesso do Python à rede privada.)")
    if not args.sem_navegador:
        webbrowser.open(endereco)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nAplicativo fechado.")


if __name__ == "__main__":
    main()
