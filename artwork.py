"""Draw an illuminated book from mirrored layers of paper."""

from pathlib import Path
import random

rng = random.Random(14)
art = [
    """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 660">
<defs>
<linearGradient id="paper"><stop stop-color="#ffb436"/><stop offset=".08" stop-color="#fff0a6"/><stop offset=".49" stop-color="#ffac3e"/><stop offset=".9" stop-color="#ec5016"/><stop offset="1" stop-color="#ffbd57"/></linearGradient>
<linearGradient id="leaf" x2=".2" y2="1"><stop stop-color="#fff7b8"/><stop offset=".52" stop-color="#ff7720"/><stop offset="1" stop-color="#73100c"/></linearGradient>
<radialGradient id="aura"><stop stop-color="#ffb000" stop-opacity=".85"/><stop offset=".5" stop-color="#ff5200" stop-opacity=".48"/><stop offset="1" stop-color="#ff3000" stop-opacity="0"/></radialGradient>
<radialGradient id="shade"><stop stop-color="#0c0101"/><stop offset="1" stop-color="#120408" stop-opacity="0"/></radialGradient>
</defs>
<ellipse cx="500" cy="578" rx="482" ry="75" fill="url(#shade)"/>
<ellipse cx="500" cy="385" rx="490" ry="280" fill="url(#aura)"/>"""
]
for i in range(245):
    x = rng.uniform(80, 920)
    y = rng.uniform(80 + abs(x - 500) * 0.44, 478)
    r = rng.random() ** 3 * 4 + 0.45
    art.append(
        f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{r * 0.53:.1f}" ry="{r:.1f}" fill="{rng.choice(["#fff4a8", "#ff9b42", "#ff550d"])}" transform="rotate(25 {x:.1f} {y:.1f})"/>'
    )
for direction in [1, -1]:
    art.append(f'<g transform="translate(500 0) scale({direction} 1)">')
    art.append(
        '<path d="M-2 552L456 467V488L26 586Q15 604 -2 603" fill="#400d10" stroke="#e45b28" stroke-width="4"/>'
    )
    for i in range(36):
        t = i / 35
        x = int(441 - 66 * t * t + 4 * rng.random())
        y = int(469 - 155 * t * t)
        art.append(
            f'<path d="M0 {580 - i} Q140 {550 - 8 * i} {x} {y} l-58 -113 L0 428Z" fill="url(#leaf)" stroke="#6b1809" stroke-width="1.6"/>'
        )
    for i in range(7):
        x = 366 - i * 39
        y = 309 - i * 26
        art.append(
            f'<path d="M0 543 Q{112 - i * 19} {273 - i * 12} {x} {y} l-47 -86 Q{66 - i * 12} {175 - i * 9} 0 428Z" fill="url(#paper)" stroke="#ffdc83" stroke-width="2"/>'
        )
    art.append("</g>")
art.append("""<ellipse cx="500" cy="388" rx="193" ry="175" fill="url(#aura)"/>
<path fill="url(#leaf)" d="M499 375C375 313 548 215 481 77C604 151 509 233 546 263Q569 236 578 202Q633 323 499 375Z"/>
<path fill="#fff3a2" d="M500 375Q456 329 523 232C498 282 569 314 500 375Z"/>
</svg>""")
Path("public/scene.svg").write_text("\n".join(art))
