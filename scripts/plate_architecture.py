"""Draw the sentence encoder, discourse attention and length-adaptive router."""
import argparse
from pathlib import Path
import warnings
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np

W = 159.20 * 72 / 25.4
INK, MUTED, HAIR = "#1F2328", "#485969", "#C4CDD3"
# Layer 1, head 1 in the discrete model, with 31 valid, standardized mean inputs.
ATTENTION = np.array([[0.0917314738035202, 0.10800814628601074, 0.09552645683288574, 0.059556178748607635, 0.024344129487872124,
  0.024783769622445107, 0.022852951660752296, 0.017261408269405365, 0.029784051701426506, 0.030907224863767624,
  0.02567647024989128, 0.023730114102363586, 0.03662915155291557, 0.07938987016677856, 0.15222598612308502,
  0.17759265005588531],
 [0.082575723528862, 0.09342759847640991, 0.08644949644804001, 0.06156151369214058, 0.029314961284399033,
  0.03229650855064392, 0.03017156571149826, 0.02198287658393383, 0.03489468991756439, 0.03604681044816971,
  0.030455058440566063, 0.027823833748698235, 0.0398663654923439, 0.07943608611822128, 0.14369992911815643,
  0.16999691724777222],
 [0.08013153821229935, 0.09274251759052277, 0.0862533450126648, 0.0605984590947628, 0.02728637307882309,
  0.03298332542181015, 0.03232225403189659, 0.02292676828801632, 0.039040371775627136, 0.03957156464457512,
  0.031709276139736176, 0.027312686666846275, 0.0374668724834919, 0.07706392556428909, 0.14280904829502106,
  0.16978159546852112],
 [0.06807544827461243, 0.08964581042528152, 0.08068761229515076, 0.0465567409992218, 0.013709800317883492,
  0.0185251384973526, 0.01933099515736103, 0.012940458953380585, 0.029641369357705116, 0.029346248134970665,
  0.020970892161130905, 0.017489157617092133, 0.0289912186563015, 0.0869845300912857, 0.20120935142040253,
  0.23589523136615753],
 [0.07755251228809357, 0.11216537654399872, 0.08599201589822769, 0.033443547785282135, 0.00584714999422431,
  0.007473819889128208, 0.00777438934892416, 0.005072280298918486, 0.015892866998910904, 0.015332006849348545,
  0.00989822018891573, 0.008364256471395493, 0.018001079559326172, 0.07973261922597885, 0.2409113347530365,
  0.27654653787612915],
 [0.10561873018741608, 0.1493881344795227, 0.10978676378726959, 0.04171241819858551, 0.007378786336630583,
  0.008544959127902985, 0.008510904386639595, 0.0057197194546461105, 0.01788950152695179, 0.017741171643137932,
  0.011534782126545906, 0.009311214089393616, 0.018426628783345222, 0.06883340328931808, 0.19349296391010284,
  0.22610989212989807],
 [0.1258534938097, 0.16987530887126923, 0.11817187815904617, 0.043408576399087906, 0.007570276502519846,
  0.00817614421248436, 0.0077022043988108635, 0.005046240519732237, 0.015940271317958832, 0.016467642039060593,
  0.01089299563318491, 0.00873666163533926, 0.017495550215244293, 0.06178688630461693, 0.17342112958431244,
  0.209454745054245],
 [0.10889852792024612, 0.1475374400615692, 0.09431716054677963, 0.029690511524677277, 0.003841295838356018,
  0.004336681682616472, 0.003977935295552015, 0.0022838860750198364, 0.008817083202302456, 0.009591753594577312,
  0.006122214253991842, 0.005048539023846388, 0.013099249452352524, 0.06354612112045288, 0.221006378531456,
  0.27788519859313965],
 [0.09482137858867645, 0.1266554296016693, 0.08600900322198868, 0.030357051640748978, 0.004146032966673374,
  0.005194384604692459, 0.0048746210522949696, 0.0026520011015236378, 0.010934029705822468, 0.012732221744954586,
  0.00796788651496172, 0.005982350092381239, 0.014412377029657364, 0.06614954024553299, 0.22517482936382294,
  0.3019368350505829],
 [0.07694203406572342, 0.10450594872236252, 0.07394731789827347, 0.027629446238279343, 0.003825544146820903,
  0.004990753717720509, 0.0047397129237651825, 0.0025575868785381317, 0.010608443059027195, 0.012566027231514454,
  0.008006945252418518, 0.0061075990088284016, 0.015139615163207054, 0.07231823354959488, 0.2464948445558548,
  0.32961997389793396],
 [0.05032777041196823, 0.07413320243358612, 0.04963091015815735, 0.015662292018532753, 0.0015458565903827548,
  0.0021488647907972336, 0.0020821017678827047, 0.0010512692388147116, 0.005406644195318222, 0.006411755923181772,
  0.003936736844480038, 0.003190909046679735, 0.010453596711158752, 0.07263314723968506, 0.3036626875400543,
  0.3977222442626953],
 [0.0338338240981102, 0.0530129112303257, 0.0324072390794754, 0.008438296616077423, 0.0005976389511488378,
  0.0008641286403872073, 0.0008414010517299175, 0.0003958074958063662, 0.002462072530761361, 0.0028975382447242737,
  0.0017330420669168234, 0.0015335595235228539, 0.006836074870079756, 0.06820832937955856, 0.3461528420448303,
  0.43978533148765564],
 [0.027001241222023964, 0.04225816950201988, 0.02613607421517372, 0.007170969620347023, 0.000522147340234369,
  0.0007970130536705256, 0.0007860803161747754, 0.00035961144021712244, 0.00218602130189538, 0.0025540709029883146,
  0.0015419735573232174, 0.0014208971988409758, 0.006823096890002489, 0.07113482803106308, 0.35854196548461914,
  0.4507659375667572],
 [0.040338337421417236, 0.056411996483802795, 0.037081968039274216, 0.012934564612805843, 0.0014680178137496114,
  0.0021846715826541185, 0.002111460082232952, 0.0010027671232819557, 0.00454319640994072, 0.005314227659255266,
  0.003485584631562233, 0.0031656234059482813, 0.011689492501318455, 0.08142931014299393, 0.32321327924728394,
  0.4136255085468292],
 [0.04555356875061989, 0.06112399697303772, 0.043720487505197525, 0.017893029376864433, 0.0025891077239066362,
  0.003973125945776701, 0.003902154043316841, 0.0018841908313333988, 0.007450810633599758, 0.008682481944561005,
  0.005726448725908995, 0.004868876188993454, 0.0146389901638031, 0.08308259397745132, 0.2984355092048645,
  0.39647459983825684],
 [0.05087193846702576, 0.06832654774188995, 0.05163360387086868, 0.02241489477455616, 0.003541965503245592,
  0.0054674819111824036, 0.005470926873385906, 0.0027270971331745386, 0.010471193119883537, 0.012066985480487347,
  0.007718043867498636, 0.006069524679332972, 0.015786733478307724, 0.0801125094294548, 0.27786022424697876,
  0.3794603943824768]])

def setup_rc() -> None:
    warnings.filterwarnings("error", message=r"Glyph .* missing from .*font")
    mpl.rcParams.update({
        "font.family": "Arial",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.default": "regular",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.bbox": None,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#222222",
        "text.color": "#1F2328",
        "axes.labelcolor": "#1F2328",
        "xtick.color": "#33383E",
        "ytick.color": "#33383E",
        "font.size": 8.5,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.pad": 2.6,
        "ytick.major.pad": 3.2,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
    })
    font_manager.findfont("Arial", fallback_to_default=False)

def tint(color, strength):
    return tuple(1 - strength * (1 - np.array(colors.to_rgb(color))))


class Diagram:
    """Point coordinates with an upper-left origin. Every stroke is auditable."""
    def __init__(self, height):
        self.blue, self.red, self.green = "#2C4257", "#8C2F39", "#0B7A75"
        self.gold = "#B86B27"
        self.h = height
        self.fig = plt.figure(figsize=(W/72, height/72), dpi=150)
        self.ax = self.fig.add_axes([0,0,1,1], xlim=(0,W), ylim=(height,0))
        self.ax.axis("off")
        self.strokes = []
        self.labels = []

    def txt(self, x, y, s, size=8.5, bold=False, color=INK, align="left", italic=False):
        t = self.ax.text(x, y, s, fontsize=size, ha=align, va="center", color=color,
                         fontweight="bold" if bold else "normal", fontstyle="italic" if italic else "normal",
                         linespacing=1.23, zorder=8, clip_on=False)
        self.labels.append(t)
        return t

    def patch(self, artist, desc):
        self.ax.add_patch(artist)
        self.strokes.append((artist, desc))
        return artist

    def line(self, coords, color=INK, lw=.75, desc="connector", dashed=False):
        x,y = zip(*coords)
        line, = self.ax.plot(x,y, color=color, lw=lw, ls="--" if dashed else "-",
                             solid_capstyle="round", zorder=3, clip_on=False)
        self.strokes.append((line, desc))
        return line

    def arrow(self, coords, color=INK, lw=.8, curve=0):
        if len(coords)>2:
            self.line(coords[:-1],color,lw)
        self.patch(FancyArrowPatch(coords[-2],coords[-1],arrowstyle="-|>", shrinkA=0,shrinkB=0,
                   mutation_scale=6.2, lw=lw, color=color, connectionstyle=f"arc3,rad={curve}",
                   zorder=4, clip_on=False),"arrow")

    def box(self, x,y,w,h, color, fill=None, radius=0, lw=.75):
        fill = tint(color,.075) if fill is None else fill
        if radius:
            obj=FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={radius}",
                               facecolor=fill, edgecolor=color, lw=lw, zorder=2)
        else:
            obj=Rectangle((x,y),w,h,facecolor=fill,edgecolor=color,lw=lw,zorder=2)
        return self.patch(obj,"module border")

    def circle(self,x,y,r,color,fill="white",lw=.75):
        return self.patch(Circle((x,y),r,edgecolor=color,facecolor=fill,lw=lw,zorder=5),"circle")

    def poly(self,coords,ec,fc,lw=.55):
        return self.patch(Polygon(coords,closed=True,facecolor=fc,edgecolor=ec,lw=lw,zorder=2),"polygon")

    def panel(self, tag, title, y, x=10):
        self.box(7,y-10,W-14,20,"#F3F5F7",fill="#F3F5F7",lw=0)
        self.txt(x+1,y,tag,12,True,"#111111")
        self.txt(x+14.5,y,title,10.8,True,self.blue)

    def block(self,x,y,w,h,title,details,color,rad=0,fill=None,size=8.4):
        self.box(x,y,w,h,color,fill,rad)
        lines = [title, *details]
        step=12.1
        for i,s in enumerate(lines):
            self.txt(x+w/2,y+h/2+(i-(len(lines)-1)/2)*step,s,
                     size+.15 if i==0 else size,i==0,color if i==0 else INK,"center")

    def pill(self,x,y,w,s,color):
        self.box(x,y,w,15,color,fill="white",radius=7.5,lw=.65)
        self.txt(x+w/2,y+7.5,s,8.25,True,color,"center")

    def concat(self,x,y,color):
        self.circle(x,y,5.2,color)
        self.line([(x-2.4,y),(x+2.4,y)],color,.85).set_zorder(6)
        self.line([(x,y-2.4),(x,y+2.4)],color,.85).set_zorder(6)


def slab(d,x,y,w,h,c,dx=7,dy=5):
    d.poly([(x,y),(x+dx,y-dy),(x+w+dx,y-dy),(x+w,y)],c,tint(c,.23))
    d.poly([(x+w,y),(x+w+dx,y-dy),(x+w+dx,y+h-dy),(x+w,y+h)],c,tint(c,.68))
    d.poly([(x,y),(x+w,y),(x+w,y+h),(x,y+h)],c,tint(c,.39))
    for j in range(1,5):
        yy=y+j*h/5
        d.line([(x+.3,yy),(x+w-.3,yy)],tint(c,.55),.4)
    for j in range(1,8):
        xx=x+j*w/8
        d.line([(xx,y+.3),(xx,y+h-.3)],tint(c,.55),.4)


def receptive_field(d,cx,y,scale):
    """Full fan-in cone for one centered output. Shared parents drawn once."""
    nodes={0}
    d.circle(cx,y,1.6,d.red,d.red,.3)
    for j,di in enumerate([16,8,4,2,1]):
        yy=y+j*10.2
        parents={q+offset for q in nodes for offset in (-di,0,di)}
        for q in sorted(nodes):
            for off in (-di,0,di):
                d.line([(cx+q*scale,yy),(cx+(q+off)*scale,yy+10.2)],
                       tint(d.red,.60),.42,desc="dilated field edge")
        for q in sorted(parents):
            d.circle(cx+q*scale,yy+10.2,.8 if j>2 else 1.25,d.red,d.red,.22)
        d.txt(181,yy+5,f"d = {di}",8.0,color=d.red,align="right")
        nodes=parents


def matrix(d,values,x,y,w,h,color):
    rows,cols=values.shape
    for i in range(rows):
        for j in range(cols):
            fill=tint(color,.06+.85*float(values[i,j]))
            d.box(x+w*j/cols,y+h*i/rows,w/cols,h/rows,"white",fill,lw=.13)
    d.box(x,y,w,h,color,fill="none",lw=.65)


def engineering():
    setup_rc()
    mpl.rcParams.update({"pdf.compression": 6, "path.simplify": False})
    d=Diagram(536)
    b,r,g,o=d.blue,d.red,d.green,d.gold
    d.panel("a","Lexicon-blind tensorization and dilated sentence encoding",16)
    d.txt(12,41,"Narrative",8.7,True,b)
    d.txt(88,41,"Input tensor",8.7,True,b)
    d.txt(181,41,"Dilated receptive field",8.7,True,r)
    d.txt(350,41,"Sentence states",8.7,True,g)
    for j,width in enumerate([29,43,34,21,41,30,37]):
        d.line([(15,62+5*j),(15+width,62+5*j)],tint(b,.8),1.3)
    d.arrow([(62,78),(81,78)],b)
    slab(d,87,65,44,28,b)
    d.arrow([(142,79),(159,79)],b)
    receptive_field(d,262,54,2.15)
    d.arrow([(334,79),(350,79)],b)
    slab(d,357,60,68,40,g)
    d.txt(35,119,"Sentences",8.3,align="center")
    d.txt(112,119,"X · 12 × L",8.7,True,b,"center")
    d.txt(255,119,"5 residual layers · 63 input steps",8.5,align="center")
    d.txt(393,119,"H · 48 × L",8.7,True,g,"center")
    d.txt(12,140,"Discrete prefix",8.7,True,b)
    d.txt(88,140,"N ≤ 160, mask M",8.5)
    d.txt(220,140,"Uniform grid",8.7,True,b)
    d.txt(290,140,"128 steps, channel 12 zeroed for TCN",8.2)
    d.txt(12,156,"1 × 1 projection → [3-tap conv → masked batch norm → GELU → dropout (0.2) + residual] × 5",8.65)
    d.panel("b","Fractional pooling, block attention and continuity",182)
    d.txt(38,207,"States",8.55,True,b,"center")
    d.txt(115,207,"Overlap weights",8.55,True,b,"center")
    d.txt(199,207,"Blocks",8.55,True,g,"center")
    d.txt(294,207,"Self-attention",8.55,True,r,"center")
    d.txt(402,207,"Fusion · 224-d",8.55,True,o,"center")
    slab(d,12,229,40,25,b,5,4)
    d.arrow([(59,242),(76,242)],b,.75)
    steps = np.arange(31)
    edges = np.arange(17)[:, None] * 31 / 16
    overlap = np.minimum(edges[1:], steps + 1) - np.maximum(edges[:-1], steps)
    weights = (np.maximum(overlap, 0) * (16 / 31)).astype(np.float32)
    matrix(d,weights/weights.max(),80,222,69,40,b)
    d.arrow([(154,241),(170,241)],b)
    slab(d,175,229,42,26,g)
    d.arrow([(227,241),(257,241)],g)
    # Query-key weights from the frozen discrete model on a specified reference input.
    weights = ATTENTION
    matrix(d,(weights-weights.min())/np.ptp(weights),265,218,52,48,r)
    d.arrow([(323,240),(365,240)],r)
    d.txt(39,278,"48 × L",8.25,align="center")
    d.txt(114,278,"16 × L",8.25,align="center")
    d.txt(199,278,"16 × 48",8.25,align="center")
    d.txt(292,278,"16 × 16",8.25,align="center")
    start=371
    for width,c in [(26,b),(26,r),(9,o)]:
        d.box(start,231,width,18,c,tint(c,.48),lw=.6)
        start+=width
    d.arrow([(39,225),(39,215),(382,215),(382,230)],b,.65)
    d.arrow([(223,252),(240,252),(240,287),(427,287),(427,250)],o,.7)
    d.arrow([(401,249),(401,266)],o,.75)
    d.txt(401,279,r"$z_{\mathrm{seq}}$",11.2,align="center")
    d.line([(12,292),(439,292)],HAIR,.6)
    d.txt(12,305,"Block moments",8.7,True,g)
    d.txt(12,320,"μ = W Hᵀ",8.45)
    d.txt(12,334,"[μ, σ] → 96 → 48",8.45)
    d.txt(118,305,"Adjacent transitions",8.7,True,o)
    d.txt(118,320,"Δ¹C (15), Δ²C (14), cos (15)",8.3)
    d.txt(118,334,"Pooled transitions → 242 → 32",8.45)
    d.txt(254,305,"Gated blocks → 2 × pre-LN, 4 heads",8.7,True,r)
    d.txt(254,320,"Frozen weights · layer 1, head 1",8.25)
    d.txt(254,334,"Mean-input probe · 16 queries × 16 keys",8.25)
    d.panel("c","Document scoring, calibration and switch localization",359)
    d.txt(12,382,"Full-stack components",8.8,True,b)
    d.txt(177,382,"Logit-space gate",8.8,True,r)
    d.txt(328,382,"Length calibration",8.8,True,g)
    for j,(t,c) in enumerate([("Uniform TCN · 92.5k",b),("Spectral net · 16.5k",o),("Scalar GBDT · 100 trees",g)]):
        yy=395+21*j
        d.block(12,yy,133,16,t,[],c,size=8.15)
        d.line([(145,yy+8),(153,yy+8)],c,.75)
    d.line([(153,403),(153,445)],b)
    d.arrow([(153,424),(173,424)],b)
    d.box(175,395,129,58,r,fill=tint(r,.055))
    d.txt(182,406,"≤24",8.5,True,r)
    d.txt(216,406,"Short logit",8.5)
    d.txt(182,424,"25–71",8.5,True,r)
    d.txt(216,424,"w = (N − 24)/48",8.5)
    d.txt(182,442,"≥72",8.5,True,r)
    d.txt(216,442,"Full-stack logit",8.5)
    d.arrow([(304,424),(321,424)],r)
    d.box(323,395,116,58,g,fill=tint(g,.055))
    d.txt(381,407,"Nominal 1% FPR",8.6,True,g,"center")
    d.txt(381,424,"4–15   /   16–31",8.4,align="center")
    d.txt(381,440,"32–63   /   ≥64",8.4,align="center")
    d.txt(12,468,"Short logit",8.65,True,r)
    d.txt(76,468,"Discrete TCN + length-residualized prefix scalar",8.45)
    d.arrow([(242,461),(242,454)],r,.7)
    d.line([(12,481),(439,481)],HAIR,.65)
    d.txt(12,495,"Input attribution",8.8,True,b)
    d.txt(12,512,"32-step integrated gradients",8.4)
    d.txt(203,495,"Switch localization on the discrete prefix",8.8,True,g)
    d.txt(203,512,"CUSUM on H, with 15 block ΔL1 values at N ≥ 48",8.35)
    return d
def save_architecture(path):
    with mpl.rc_context():
        diagram = engineering()
        diagram.fig.savefig(path, metadata={"CreationDate": None, "ModDate": None,
                                            "Title": "Lexicon-blind dual-scale architecture and length-adaptive routing"})
        plt.close(diagram.fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("Figure_1.pdf"))
    save_architecture(parser.parse_args().output)
