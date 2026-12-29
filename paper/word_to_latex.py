"""Turn pandoc's LaTeX of the plain Word paper into a clean article. Run in the folder that holds raw.tex and media/."""
import re
t = open('raw.tex').read()
b = t.split(r'\begin{document}', 1)[1].rsplit(r'\end{document}', 1)[0]
title, rest = b.split(r'\textbf{Abstract}', 1)
abst, rest = rest.split(r'\textbf{Keywords}', 1)
i = rest.index(r'\hypertarget{introduction}')
kw, body = rest[:i].strip(), rest[i:]
tl = [' '.join(x.split()) for x in title.strip().split('\n\n')]
# headings
body = re.sub(r'\\hypertarget\{[^}]*\}\{%\n\\(sub)?section\{(.*?)\}\\label\{([^}]*)\}\}', lambda m: '\\' + (m[1] or '') + 'section' + ('' if re.match(r'\d', m[2]) else '*') + '{' + re.sub(r'^[\d.]+\s+', '', ' '.join(m[2].split())) + '}', body, flags=re.S)
# equations
E = [r's(t) = \max\{\, l(t) - y(t+h),\; y(t+h) - u(t) \,\}',
     r'q(r) \leftarrow q(r) + \eta\,\bigl( m(r, t-h) - \alpha \bigr), \qquad \alpha = 0.10',
     r'p(t) = P\bigl( y(t+h) > c \mid F(t) \bigr)',
     r'\mathrm{BS} = \frac{1}{N} \sum (p - E)^2 \approx \mathrm{REL} - \mathrm{RES} + \mathrm{UNC}',
     r'\mathrm{REL} = \sum_k w(k)\,\bigl( \bar p(k) - \bar E(k) \bigr)^2, \qquad \mathrm{RES} = \sum_k w(k)\,\bigl( \bar E(k) - \bar E \bigr)^2',
     r'\operatorname{logit} p^{\prime} = \operatorname{logit} p + \operatorname{logit} \pi^{\prime} - \operatorname{logit} \pi',
     r'\frac{1}{T} \sum m(r) - \alpha = \frac{q(r, T) - q(r, 0)}{\eta\, T}',
     r'V = \frac{s(\text{climate}) - s(\text{forecast})}{s(\text{climate}) - s(\text{perfect})}']
for n, e in enumerate(E, 1):
    body, k = re.subn(r'\n\n\\emph\{(?:(?!\n\n).)*?\}\s+\(%d\)\n\n' % n, lambda m: '\n\n\\begin{equation}\n' + e + '\n\\end{equation}\n\n', body, flags=re.S)
    assert k == 1, (n, k)
# tables: caption, small type; notes stay below
body, nt = re.subn(r'\n\nTable (\d+): ((?:(?!\n\n).)*)\n\n(\\begin\{longtable\}\[\]\{.*?@\{\}\})\n(.*?\\end\{longtable\})', lambda m: '\n\n\\need{%d\\baselineskip}\n{\\footnotesize\n' % min(40, 5 + 1.3 * m[4].count('\\\\\n')) + m[3] + '\n\\caption{' + ' '.join(m[2].split()) + '}\\\\\n' + m[4] + '\n}', body, flags=re.S)
# figures
def fig(m):
    return '\n\n\\begin{figure}[htbp]\n\\centering\n\\includegraphics[width=0.7\\linewidth]{' + m[1].replace('./media', 'figures') + '}\n\\caption{' + ' '.join(m[2].split()) + '}\n\\end{figure}\n\n'
body, nf = re.subn(r'\n\n\\includegraphics\[[^\]]*\]\{([^}]*)\}\n\nFigure \d+: ((?:(?!\n\n).)*)(?=\n\n)', fig, body, flags=re.S)
print(nt, 'tables', nf, 'figures', body.count('longtable}[]'), body.count('includegraphics'))
body = re.sub(r'\{\[\}(\d+)\{\]\}', r'[\1]', body)
# bullets and references
body = re.sub(r'\n\n•\s+', '\n\n\\\\noindent\\\\hangindent=1.5em\\\\hangafter=1 \\\\textbullet\\\\ ', body)
h, r = body.split(r'\section*{References}', 1)
items = re.split(r'\n\n\[(\d+)\]\s*', r)
body = h + '\\begin{thebibliography}{99}\n' + '\n'.join(f'\\bibitem{{r{n}}} {x.strip()}' for n, x in zip(items[1::2], items[2::2])) + '\n\\end{thebibliography}\n'
print(body.count('\\bibitem'), 'references')
def cite(m):
    return '\\cite{' + ','.join('r' + n for n in re.findall(r'\d+', m[0])) + '}'
h, r = body.split('\\begin{thebibliography}', 1)
h = re.sub(r'\[\d+\](?:,\s*\[\d+\])*', cite, h)
body = h + '\\begin{thebibliography}' + r
pre = r'''% Compile with XeLaTeX (in Overleaf: Menu, Compiler, XeLaTeX)
\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,graphicx,longtable,booktabs,array,calc}
\usepackage{fontspec}
\setmainfont{FONT}
\usepackage[hidelinks]{hyperref}
\usepackage{newunicodechar}
SYMBOLS
\setlength{\emergencystretch}{3em}
\providecommand{\tightlist}{}
% start a new page when less than this height is left, so that short tables stay whole
\newcommand{\need}[1]{\par\ifdim\dimexpr\pagegoal-\pagetotal\relax<\dimexpr#1\relax\newpage\fi}
'''
sym = {'₀': '$_0$', '₁': '$_1$', '₂': '$_2$', '₃': '$_3$', '²': '\\textsuperscript{2}', '³': '\\textsuperscript{3}', '′': '$^{\\prime}$', '←': '$\\leftarrow$', '→': '$\\rightarrow$', '−': '$-$', '≈': '$\\approx$', '≥': '$\\geq$', '≤': '$\\leq$', '≠': '$\\neq$',
       'Δ': '$\\Delta$', 'α': '$\\alpha$', 'η': '$\\eta$', 'π': '$\\pi$', 'κ': '$\\kappa$', 'Σ': '$\\Sigma$', 'µ': '\\textmu ', 'ᵃ': '\\textsuperscript{a}', 'ᵇ': '\\textsuperscript{b}', '×': '$\\times$', '÷': '$\\div$', '±': '$\\pm$'}
# combining bars in running text
body = re.sub(r'([A-Za-z])\u0304', r'$\\bar{\1}$', body)
pre = pre.replace('FONT', 'lmroman10-regular.otf}[BoldFont=lmroman10-bold.otf,ItalicFont=lmroman10-italic.otf,BoldItalicFont=lmroman10-bolditalic.otf').replace('SYMBOLS', '\n'.join('\\newunicodechar{%s}{%s}' % kv for kv in sym.items()))
pre = pre.replace(']{', ']{') .replace('BoldItalicFont=lmroman10-bolditalic.otf}', 'BoldItalicFont=lmroman10-bolditalic.otf]')
out = pre + '\\title{' + tl[0] + '}\n\\author{' + tl[1] + '\\\\[4pt]\n{\\small ' + '}\\\\\n{\\small '.join(tl[2:]) + '}}\n\\date{}\n\n\\begin{document}\n\\maketitle\n\\begin{abstract}\n' + abst.strip() + '\n\\end{abstract}\n\n\\noindent\\textbf{Keywords:} ' + kw + '\n\n' + body + '\n\\end{document}\n'
open('tex/paper.tex', 'w').write(out)
print('other characters:', sorted({c for c in out if ord(c) > 0x17f and c not in sym and c not in '–—‘’“”…•'}))
