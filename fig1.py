import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':8})
RED='#c0392b'
fig,ax=plt.subplots(figsize=(7.1,2.1));ax.set_xlim(0,14.2);ax.set_ylim(-1.0,4.3);ax.axis('off')
ax.add_patch(FancyBboxPatch((2.6,0.7),2.8,2.8,boxstyle='round,pad=0.02,rounding_size=0.1',fc='#dce9f7',ec='k',lw=0.7))
ax.text(4.0,2.1,'Folded Grover coin\n$S\\approx G(\\theta)$\n(2 coupler layers\n+ mirror bank)',ha='center',va='center',fontsize=8)
# external ports
ax.plot([0.9,2.6],[3.0,3.0],'k',lw=0.9);ax.plot([0.9,2.6],[1.2,1.2],'k',lw=0.9)
ax.text(0.85,3.0,'laser in',ha='right',va='center');ax.text(0.85,1.2,'$T$ detector',ha='right',va='center',color=RED)
ax.text(2.3,3.12,'1',color=RED,fontsize=8);ax.text(2.3,1.32,'2',color=RED,fontsize=8)
ax.text(1.4,3.4,'pick-off coupler\n(separates $R$ det.)',ha='center',va='bottom',fontsize=6.8,color='#555')
# arms
def arm(y,ph,lab,loop_lab):
    ax.plot([5.4,8.0],[y,y],'k',lw=0.9);ax.text(5.55,y+0.18,lab,color=RED,fontsize=8)
    ax.add_patch(Rectangle((6.1,y-0.14),0.7,0.28,fc='#f5cba7',ec='k',lw=0.5));ax.text(6.45,y+0.42,ph,ha='center',fontsize=8)
    ax.add_patch(Rectangle((8.0-0.0,y-0.12),0.55,0.24,fc='#d5f5e3',ec='k',lw=0.5))
    ax.add_patch(Circle((9.3,y),0.75,fill=False,ec=RED,lw=1.0));ax.plot([8.55,8.55],[y,y],'k')
    ax.text(9.3,y-1.12 if y<2 else y+1.0,loop_lab,ha='center',fontsize=7)
arm(3.2,'$\\varphi_1$','3','Sagnac loop mirror ($\\kappa$)')
arm(0.9,'$\\varphi_2$','4','Sagnac loop mirror ($\\kappa$)')
# Bragg alternative
for y,t in [(3.2,'Bragg mirror, $R=\\tanh^2\\kappa_gL$'),(0.9,'Bragg mirror (arm 2)')]:
    ax.plot([11.0,14.0],[y,y],'k',lw=0.9)
    for k in range(14): ax.add_patch(Rectangle((11.9+0.14*k,y-0.12),0.07,0.24,fc='#34495e',ec='none'))
    ax.text(12.5,y+0.4 if y>2 else y-0.5,t,ha='center',fontsize=7)
ax.text(10.15,2.05,'or',ha='center',fontsize=7,style='italic')
ax.text(7.1,-0.85,'effective response:  $S=-|a\\rangle\\langle a|+\\tau|s\\rangle\\langle s|$,   $R=|\\tau-1|^2/4$',ha='center',fontsize=8)
fig.savefig('f1.png',bbox_inches='tight',dpi=220)
