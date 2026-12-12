import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from PIL import Image, ImageDraw, ImageFont
import mock
O = '/home/user/pm-agent-dashboard/camiseta'
M = O + '/mockups'
F = lambda s, w='Regular': (lambda f: (f.set_variation_by_name(w), f)[1])(ImageFont.truetype(mock.FONTS['F2'][0], s))
def cap(code):
    p, c, f = code.split('_')[:3]
    P = mock.POS[p]
    return (f"{p} · {P['label']} · {P['w']} cm · {'2 linhas' if P['lines']==2 else '1 linha'}",
            f"{c} {mock.COLORS[c][3]} · {f} {mock.FONTS[f][2]}")
sections = [
  ('Instrument Serif itálico (F1) — cores prioritárias', [f'{p}_{c}_F1' for c in ['C1','C3','C4'] for p in ['P1','P2','P3','P4','P5','P6']], 6),
  ('Inter regular (F2) — cores prioritárias', [f'{p}_{c}_F2' for c in ['C1','C3','C4'] for p in ['P1','P2','P3','P4','P5','P6']], 6),
  ('Outras cores (F1) e IBM Plex Mono (F3)', [f'{p}_{c}_F1' for c in ['C2','C5','C6'] for p in ['P2','P3','P6']] + [f'{p}_{c}_F3' for c in ['C1','C4'] for p in ['P2','P3']], 6),
]
def build(sections, path, src, tw):
    pad, caph, head = 30, 78, 90
    cols = max(s[2] for s in sections)
    W = pad + cols*(tw+pad)
    rows = []
    for title, codes, n in sections:
        ims = [Image.open(f'{src}/{c}.png').convert('RGB') for c in codes]
        th = max(round(i.height*tw/i.width) for i in ims)
        rows.append((title, codes, ims, th, n))
    H = pad + sum(head + ((len(c)+n-1)//n)*(th+caph+pad) for _, c, _, th, n in rows) + 60
    sheet = Image.new('RGB', (W, H), '#F7F6F3'); d = ImageDraw.Draw(sheet)
    d.text((pad, pad-10), 'fumar uns baseados e comer umas coisinhas. — prancha de contato', font=F(30, 'Medium'), fill='#222')
    y = pad + 40
    for title, codes, ims, th, n in rows:
        d.text((pad, y+20), title, font=F(26, 'SemiBold'), fill='#222'); y += head
        for i, (code, im) in enumerate(zip(codes, ims)):
            x = pad + (i % n)*(tw+pad); yy = y + (i//n)*(th+caph+pad)
            t = im.resize((tw, round(im.height*tw/im.width)), Image.LANCZOS); sheet.paste(t, (x, yy))
            a, b = cap(code.replace('_close', ''))
            d.text((x, yy+t.height+8), code.replace('_close',''), font=F(19, 'SemiBold'), fill='#111')
            d.text((x, yy+t.height+32), a, font=F(15), fill='#444')
            d.text((x, yy+t.height+52), b, font=F(15), fill='#444')
        y += ((len(codes)+n-1)//n)*(th+caph+pad)
    sheet.save(path, optimize=True)
build(sections, O + '/prancha.png', M, 440)
cl = sorted(f[:-4] for f in os.listdir(M + '/closeups'))
order = lambda c: (['F1','F2','F3'].index(c.split('_')[2]), c)
cl.sort(key=order)
build([('Close-ups das posições pequenas (P1, P2, P6)', cl, 4)], O + '/prancha_closeups.png', M + '/closeups', 640)

# HTML
html = ['<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8"><title>Camiseta — mockups</title><style>',
 'body{font-family:Inter,system-ui,sans-serif;background:#F7F6F3;color:#222;margin:32px}h1{font-weight:500}h2{font-weight:600;margin-top:48px}',
 '.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:24px}figure{margin:0}img{width:100%;display:block;background:#ddd}',
 'figcaption{font-size:13px;line-height:1.45;margin-top:6px;color:#444}figcaption b{color:#111}</style></head><body>',
 '<h1>fumar uns baseados e comer umas coisinhas. — mockups</h1>',
 '<p>Camisa M, 52 cm de peito. Clique numa imagem para abrir em 2000 px.</p>']
def fig(code, src):
    a, b = cap(code.replace('_close',''))
    return f'<figure><a href="{src}/{code}.png"><img loading="lazy" src="{src}/{code}.png" alt="{code}"></a><figcaption><b>{code}</b><br>{a}<br>{b}</figcaption></figure>'
for title, codes, _ in sections:
    html += [f'<h2>{title}</h2><div class="g">'] + [fig(c, 'mockups') for c in codes] + ['</div>']
html += ['<h2>Close-ups (P1, P2, P6)</h2><div class="g">'] + [fig(c, 'mockups/closeups') for c in cl] + ['</div></body></html>']
open(O + '/index.html', 'w').write('\n'.join(html))
