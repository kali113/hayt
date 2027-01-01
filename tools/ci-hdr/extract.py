import ast, re, sys
def block(path, name):
    lines = open(path).read().split('\n')
    i = next(i for i, l in enumerate(lines) if l.startswith('static NSString *const %s = @' % name))
    out = []
    for l in lines[i + 1:]:
        t = l.strip()
        if t.startswith('"'):
            m = re.match(r'"((?:\\.|[^"\\])*)"(;?)', t)
            out.append(ast.literal_eval('"%s"' % m.group(1)))
            if m.group(2):
                break
    return ''.join(out)
open(sys.argv[1], 'w').write(block('bridge/metal/hdr.h', 'OUT_COLOUR_SOURCE') + block('bridge/metal/layer-hud.h', 'PRESENT_SOURCE'))
