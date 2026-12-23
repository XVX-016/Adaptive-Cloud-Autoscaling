from pathlib import Path
import csv
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
Path('output/pdf').mkdir(parents=True, exist_ok=True)
Path('tmp/pdfs').mkdir(parents=True, exist_ok=True)
for key,name in [('b','segoeuib'),('r','segoeui')]: fm.registerFont(TTFont(key,'C:/Windows/Fonts/'+name+'.ttf'))
c=Canvas('output/pdf/ScaleIQ.pdf',pagesize=(600,750))
c.setTitle('ScaleIQ: How well does cloud autoscaling handle new workloads?')
c.setAuthor('ScaleIQ')
navy='#102339'; mint='#70E6BC'; teal='#007665'; grey='#50647B'; blue='#315BBB'; white='#FFFFFF'
def t(x,y,s,n=22,b='r',color=None):
    c.setFillColor(HexColor(color or fg)); c.setFont(b,n)
    assert x+fm.stringWidth(s,b,n)<586,s
    c.drawString(x,750-y,s)
def start(i,source,dark=False):
    global fg,accent,bg
    fg,accent,bg=(white,mint,navy) if dark else (navy,teal,white)
    c.setFillColor(HexColor(bg));c.rect(0,0,600,750,fill=1,stroke=0)
    t(40,48,'ScaleIQ',23,'b',accent);t(503,46,f'0{i} / 05',15,'b')
    t(40,718,source,14,'r',mint if dark else grey)
def lines(y,ss,size=23,gap=31,font='r',col=None):
    for i,s in enumerate(ss):t(40,y+i*gap,s,size,font,col)
def chart(fig,y,h):
    f='tmp/pdfs/plot.png';fig.savefig(f,dpi=220,facecolor=bg);plt.close(fig)
    c.drawImage(f,32,750-y-h,536,h)
source=Path('docs/report_tables.md').read_text(encoding='utf8')
u=source.split('### unseen')[1].split('### shift_a')[0]
rows={r.split(' | ')[0][2:]:r.split(' | ') for r in u.splitlines() if r.startswith(('| PPO','| DQN'))}
data=list(csv.DictReader(open('k8s/steps.csv')))
start(1,'Azure Functions day 1   /   Requests offered per 1.5-second interval',True)
lines(132,['Can an autoscaler','handle a workload','it hasn’t seen?'],51,58,'b')
lines(325,['I tested 110 trained models in simulation,','then ran one policy alongside Kubernetes.'],23,32)
fig,ax=plt.subplots(figsize=(5.36,2.35));fig.subplots_adjust(0,.19,1,.96)
ax.set_facecolor(bg);v=[int(r['requests']) for r in data]
ax.fill_between(range(500),v,color=mint,alpha=.16);ax.plot(v,color=mint,lw=1.15);ax.set_xlim(0,499);ax.set_ylim(0,max(v)*1.1);ax.axis('off')
chart(fig,406,235)
t(40,645,'0 s',15,'b',mint);t(510,645,'750 s',15,'b',mint)
t(40,431,f'Offered traffic (peak: {max(v)} requests per interval)',17,'b',mint)
c.showPage()
start(2,'Table 8   /   Unseen workload, mean over 10 training seeds')
lines(116,['Varied training cut','latency violations'],42,47,'b')
lines(213,['Both groups trained for 300,000 steps.','One varied workload parameters each episode.'],21,29)
t(40,301,'Share of simulated steps above 100 ms',19,'b')
for i,(algo,tag,label) in enumerate([('PPO','fixed300k','PPO fixed'),('PPO','rand_base','PPO randomised'),('DQN','fixed300k','DQN fixed'),('DQN','rand_base','DQN randomised')]):
    y=354+i*47+(i//2)*19;v=float(rows[algo+'_'+tag][2].split()[0]);color=teal if i%2 else grey
    t(40,y,label,18,'b',color);c.setFillColor(HexColor(color));c.rect(204,750-y-1,v*23,18,fill=1,stroke=0);t(215+v*23,y,f'{v:.2f}%',19,'b',color)
lines(599,['Both randomised policies used more VMs.','The new workload was still within the range','of demand covered by randomised training.'],21,29)
c.showPage()
start(3,'Tables 7 and 8   /   Unseen workload, reward excluding scaling penalties')
lines(116,['Five more seeds','changed the ranking'],41,47,'b')
lines(213,['I trained each PPO variant five more times.','The higher average reward switched from','no_time to plus.'],21,28)
t(40,340,'Mean reward',19,'b');t(244,340,'5 seeds',19,'b');t(425,340,'10 seeds',19,'b')
for i,tag in enumerate(['no_time','plus']):
    name='PPO_rand_'+tag
    old=source.split('## Table 7:')[1].split('| unseen | '+name+' | ')[1].split(' | ')[1].split()[0]
    cell=rows[name][3];y=389+70*i
    t(40,y,'PPO '+tag,20,'b');t(244,y,old,21,'b',teal if i==0 else grey);t(425,y,cell.split()[0],21,'b',teal if i else grey)
t(40,517,'95% bootstrap intervals for the 10-seed means',19,'b')
for i,tag in enumerate(['no_time','plus']):
    t(40,551+i*29,'PPO '+tag,18);t(244,551+i*29,'['+rows['PPO_rand_'+tag][3].split('[')[1],18)
lines(630,['Higher is better. The intervals overlap, and','the results give me no clear winner.'],21,28,'b',teal)
c.showPage()
start(4,'Local Kubernetes shadow run   /   Azure Functions day 1, 500 intervals')
lines(112,['What happened','on Kubernetes?'],41,46,'b')
lines(200,['PPO suggested replica counts. The Horizontal','Pod Autoscaler (HPA) made every decision.'],20,27)
im=Image.open('k8s/replicas.png');h=552*im.height/im.width
c.drawImage('k8s/replicas.png',24,750-245-h,552,h)
lines(590,['PPO matched the HPA in 47 of 500 intervals.','The oldest CPU timestamp repeated 450 times.','With stale readings and no control over scaling,','I couldn’t measure how PPO would perform.'],20,27)
c.showPage()
start(5,'ScaleIQ   /   Full report, source code and live demo in the post',True)
lines(116,['Where the models','hit their limits'],43,48,'b')
t(40,257,'10/10',66,'b',mint)
lines(302,['PPO plus models met the 5% violation target','on the unseen workload. The average was 2.10%.'],21,29)
t(40,431,'0/80',66,'b',mint)
lines(477,['models in the 300,000-step study met that','target on shift_b, where background demand','and burst size exceeded the training ranges.'],21,29)
lines(615,['My next test would vary burst size alone','to find where performance breaks down.'],23,31,'b',mint)
c.showPage();c.save()
