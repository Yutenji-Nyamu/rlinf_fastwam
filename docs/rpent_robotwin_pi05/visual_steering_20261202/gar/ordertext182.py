"""Use paired, object-specific prompts without prescribing a particular hand sequence."""
# Each entry consists only of referents occurring in its original official instruction.
# Index by source episode, never by evaluation seed, action, branch or order.
CANS={
    3:("red cylindrical can with silver top","bright red drink container can","rectangular plasticbox with rounded edges"),
    7:("gold-decorated aluminum can","light brown can with smooth texture","smooth blue hard plasticbox"),
    9:("medium-sized soda can","red and white beverage can","boxy light blue plasticbox"),
    10:("rounded red Coca-Cola soda container","can with rounded cylindrical shape","blue box with angled edges"),
    11:("metallic red beverage can","Coca-Cola soda can","durable plasticbox with side handle"),
    13:("metallic can with rounded edges","green red metallic soda can","blue box for storing things"),
    14:("red can with decorative label","colorful can with lime and orange design","durable plasticbox with side handle"),
    16:("red can with white lettering","Coca-Cola can","deep blue plasticbox with grooves"),
    18:("medium-sized soda can","smooth red soda can","blue box with angled edges"),
    21:("beverage can with red green graphics","palm-sized drink can","smooth blue plasticbox with handle"),
    22:("soda can with lime illustration","can with gold top lid","plasticbox with grooved sides"),
    25:("smooth red can with silver bottom","small white can with branding","plasticbox for keeping items safe"),
    27:("metal can with printed white graphics","small soda can with lime graphics","smooth blue plasticbox with handle"),
    29:("cylindrical metal can","can with red-orange text","light blue plasticbox"),
    31:("light brown can with smooth texture","white can with 3D RADY label","deep blue plasticbox with grooves"),
    33:("green red metallic soda can","red shiny can with green label","deep blue box for storage"),
    36:("red green beverage can","metallic red beverage can","plasticbox with grooved sides"),
    38:("red soda can with green accents","gold patterned beverage can","medium box with angled sides"),
    39:("small soda can with lime graphics","colorful can with lime and orange design","blue plastic rectangular storage box"),
    42:("can with red-orange text","Coca-Cola soda can","plasticbox for carrying items"),
    48:("smooth white can with accents","red green beverage can","plasticbox with rounded corners and lid"),
    49:("red cylindrical can with silver top","medium metal can","blue box with angled edges"),
}
SCAN={
    0:("black scanner","tea box","right"),
    1:("scanner with curved grip","tea-box"),
    2:("scanner with smooth black body","cardboard tea box with logo"),
    3:("lightweight handheld barcode scanner","tea-box with white TEA text"),
    6:("scanner for reading barcodes","compact tea-box"),
    7:("lightweight handheld barcode scanner","tea-box with rectangular edges"),
    8:("compact black scanner for easy grip","tea box with floral designs"),
    9:("handheld scanner","printed tea-box"),
    11:("lightweight handheld barcode scanner","leaf-patterned green tea storage"),
    12:("scanner with smooth black body","black tea-box with gold logo","left"),
    13:("barcode scanner","golden tea box"),
    14:("scanner with pointed bottom tip","bright red tea-box with logo"),
    15:("black scanner with smooth texture","smooth cube with golden leaf designs"),
    16:("rubber-grip yellow barcode scanner","green tea box"),
    17:("scanner with gray and black design","decorative tea-box"),
    18:("scanner with smooth black body","box for holding tea"),
    19:("black scanner with gray handle","tea-box","right"),
    20:("L-shaped scanner for barcode reading","rectangular tea-box"),
    21:("hand scanner with blue lens area","box for holding tea"),
}

def task_text(r):
    if r.get('tag')!='order' or r['t'] not in (3,4):return r['text']
    source=r.get('source_text',r['text'])
    if r['t']==3:
        names=CANS.get(r['i'])
        if names is None:return source
        first,second,box=names
        prompt=f'Use both arms to place the {first} and the {second} in the {box}.'
    else:
        names=SCAN[r['i']]
        scanner,tea,*side=names
        if side:
            other='left' if side[0]=='right' else 'right'
            prompt=f'Scan the {tea} held in the {other} arm with the {scanner} held in the {side[0]} arm.'
        else:prompt=f'Use the {scanner} in one hand to scan the {tea} in the other hand.'
    assert all(name in source for name in names)
    return prompt

def paired(r):
    prompt=task_text(r)
    if prompt==r['text']:return r
    return dict(r,source_text=r['text'],text=prompt)
