"""Static bedside furniture in torso_link. X is height above the floor."""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

from probe_nav_llm.ur5 import BASE

FLOOR = -.72
METAL = (.62, .68, .72)
RUBBER = (.15, .18, .20)


def box(center, size):
    offsets = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6),
             (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = [tri for a,b,c,d in quads for tri in ((a,b,c), (a,c,d))]
    return center + offsets*size, faces


def wheel(y, z):
    radius, width = .057, .035
    angle = np.linspace(0, 2*np.pi, 24, endpoint=False)
    rings = [[FLOOR + radius*(1+np.cos(t)), y+s*width/2, z+radius*np.sin(t)]
             for s in (-1, 1) for t in angle]
    faces = []
    for i in range(24):
        j = (i+1)%24
        faces.extend([(i,j,j+24), (i,j+24,i+24)])
    for i in range(1,23):
        faces.extend([(0,i+1,i), (24,24+i,25+i)])
    return rings, faces


def mattress(skin):
    # Sample the underside of the same triangles used for probe contact.
    # The cushion recovers to its unloaded height outside the body footprint.
    ys = np.linspace(-.365, .365, 75)
    zs = np.linspace(-.96, .91, 189)
    heights = np.full((len(ys), len(zs)), .03)
    for i, y in enumerate(ys):
        for j, z in enumerate(zs):
            try:
                heights[i,j] = min(.03, skin.height(y, z, posterior=True))
            except ValueError:
                continue
    heights = np.minimum(heights, gaussian_filter(minimum_filter(heights, size=3), sigma=1))
    vertices = []
    faces = []
    for i, y in enumerate(ys):
        for j, z in enumerate(zs):
            vertices.append([heights[i,j], y, z])
            if i and j:
                k = i*len(zs)+j
                a,b,c = k-len(zs)-1, k-1, k-len(zs)
                faces.extend([(a,b,k),(a,k,c)])
    # Wind the edge skirt outward around the mattress perimeter.
    grid = np.arange(len(vertices)).reshape(heights.shape)
    edge = np.r_[grid[:,0], grid[-1,1:], grid[-2::-1,-1], grid[0,-2:0:-1]]
    lower = len(vertices)
    for i, k in enumerate(edge):
        vertices.append([-.077, *vertices[k][1:]])
        j = (i+1) % len(edge)
        faces.extend([(k,lower+i,lower+j), (k,lower+j,edge[j])])
    return vertices, faces


def blanket(skin):
    """Drape a static cover over the legs, allowing it to bridge the shins."""
    lateral = np.linspace(-.384, .384, 97)
    waist_edge = -.02
    superior = np.linspace(-.978, waist_edge, 117)
    y, z = np.meshgrid(lateral, superior, indexing='ij')
    x = np.full(y.shape, .03)
    for index in np.ndindex(x.shape):
        try:
            x[index] = max(x[index], skin.height(y[index], z[index]))
        except ValueError:
            continue  # The mattress supports the fabric beyond the skin.

    # Spread support from raised knees and toes, limiting the slope of the fabric.
    x = maximum_filter(x, size=3)
    for axis, coordinates, slope in ((0, lateral, .65), (1, superior, 1.6)):
        rows = np.moveaxis(x, axis, 0)
        drop = slope * (coordinates[1] - coordinates[0])
        for i in range(1, len(rows)):
            rows[i] = np.maximum(rows[i], rows[i-1] - drop)
        for i in range(len(rows)-2, -1, -1):
            rows[i] = np.maximum(rows[i], rows[i+1] - drop)

    x = gaussian_filter(x, 1.2) + .008
    x += .005 * np.cos(52*y + 9*z + 1.4*np.sin(13*z))
    x += .006 * np.exp(-((z - (waist_edge - .015))/.009)**2)  # folded upper hem
    x -= 4*np.maximum(abs(y)-.365, 0) + 3*np.maximum(-.96-z, 0)
    vertices = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    grid = np.arange(x.size).reshape(x.shape)
    a, b, c, d = grid[:-1,:-1], grid[1:,:-1], grid[1:,1:], grid[:-1,1:]
    faces = np.stack((a,b,c,a,c,d), axis=-1).reshape(-1, 3)
    return vertices, faces


def furniture(skin):
    yield 'blanket', *blanket(skin), (.40,.61,.79)
    yield 'mattress', *mattress(skin), (.29,.49,.54)
    yield 'deck', *box((-.091,0,-.025), (.028,.75,1.89)), METAL
    for i, z in enumerate((-.63,.58)):
        yield f'pedestal{i}', *box((-.34,0,z), (.47,.115,.105)), METAL
        yield f'axle{i}', *box((-.58,0,z), (.06,.64,.07)), METAL
        for j, y in enumerate((-.29,.29)):
            yield f'fork{i}{j}', *box((-.625,y,z), (.083,.025,.045)), METAL
            yield f'caster{i}{j}', *wheel(y,z), RUBBER
    yield 'underframe', *box((-.58,0,-.025), (.07,.085,1.25)), METAL

    yield from robot_table()


def robot_table():
    top, y0, z0 = BASE[:3,3]
    thickness = .035
    yield 'robotTable', *box((top-thickness/2,y0,z0), (thickness,.38,.46)), (.45,.52,.56)
    leg_height = top-thickness-FLOOR
    for i, y in enumerate((y0-.16,y0+.16)):
        for j, z in enumerate((z0-.20,z0+.20)):
            yield f'tableLeg{i}{j}', *box((FLOOR+leg_height/2,y,z),
                                           (leg_height,.036,.036)), METAL
