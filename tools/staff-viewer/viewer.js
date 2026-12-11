'use strict';

async function loadFlight(id) {
  const folder = 'trial_' + String(id).padStart(2, '0');
  const response = await fetch('../../data/staff/' + folder + '/data_log.json');
  if (!response.ok) throw new Error('Could not load ' + folder);
  const rows = await response.json();
  const first = rows[0];
  if (!first) throw new Error('Empty recording in ' + folder);
  const gaps = [];
  const samples = rows.map((row, index) => {
    const prior = rows[index - 1];
    if (prior && (row.timestep !== prior.timestep + 1 || row.timestamp - prior.timestamp > 0.1)) {
      gaps.push(index);
    }
    return [row.timestamp - first.timestamp, row.state.x - first.state.x,
            row.state.y - first.state.y, row.state.z, row.timestep];
  });
  return {id, samples, gaps};
}

function showFlights(flights) {
  const byId=id=>document.getElementById(id), select=byId('flight'), slider=byId('time'), play=byId('play'), overlay=byId('overlay');
  for(const f of flights){select.add(new Option('Trial '+String(f.id).padStart(2,'0'),String(f.id)));f.breaks=new Set(f.gaps);}
  let flight,elapsed=0,playing=false,raf=0,epoch=0;
  const cameraStage=byId('camera-stage'), frameStatus=byId('frame-status'), frameLabel=byId('frame-label');
  const imageCache=new Map();
  let wantedImage=null, cameraIndex=null, framePeriod=0;
  const maxTime=()=>flight.samples.at(-1)[0];

  function displayFrame(image){
   if(image!==wantedImage)return;
   if(image.naturalWidth){
    frameStatus.hidden=true;
    cameraStage.append(image);
   }else{
    frameStatus.textContent='Camera frame unavailable';
   }
  }
  function cameraImage(index){
   if(imageCache.has(index))return imageCache.get(index);
   const trial=String(flight.id).padStart(2,'0');
   const number=String(flight.samples[index][4]).padStart(6,'0');
   const image=new Image();
   image.alt='Trial '+trial+', onboard camera frame '+number;
   image.onload=()=>displayFrame(image);
   image.onerror=()=>displayFrame(image);
   imageCache.set(index,image);
   image.src='../../data/staff/trial_'+trial+'/images/frame_'+number+'.jpg';
   return image;
  }
  function updateCamera(index,gap){
   const nextIndex=gap?-1:index;
   if(nextIndex===cameraIndex)return;
   cameraIndex=nextIndex;
   wantedImage=null;
   cameraStage.querySelector('img')?.remove();
   frameStatus.hidden=false;
   if(gap){
    frameLabel.textContent='';
    frameStatus.textContent='Gap in recording';
    return;
   }
   frameLabel.textContent='Frame '+String(flight.samples[index][4]);
   frameStatus.textContent='Loading frame…';
   // Keep a short look-ahead so playback does not load an entire flight on selection.
   for(const key of imageCache.keys())if(key<index-1||key>index+4)imageCache.delete(key);
   wantedImage=cameraImage(index);
   if(wantedImage.complete)displayFrame(wantedImage);
   for(let j=index+1;j<=Math.min(index+4,flight.samples.length-1);j++)cameraImage(j);
  }
  function canvas(id){
   const el=byId(id),w=el.clientWidth,h=el.clientHeight,d=window.devicePixelRatio||1;
   if(el.width!==Math.round(w*d)||el.height!==Math.round(h*d)){el.width=Math.round(w*d);el.height=Math.round(h*d);}
   const c=el.getContext('2d');c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,w,h);c.font='12px Arial';c.lineJoin='round';return {c,w,h};
  }
  function grid(c,box,xTicks,yTicks,X,Y,xName,yFmt){
   const [l,r,t,b]=box; c.fillStyle='#53645a';c.strokeStyle='#dde3da';c.lineWidth=1;
   xTicks.forEach(x=>{c.beginPath();c.moveTo(X(x),t);c.lineTo(X(x),b);c.stroke();c.textAlign='center';c.fillText(x,X(x),b+16);});
   yTicks.forEach(y=>{c.beginPath();c.moveTo(l,Y(y));c.lineTo(r,Y(y));c.stroke();c.textAlign='right';c.fillText(yFmt(y),l-6,Y(y)+4);});
   c.textAlign='center';c.fillText(xName,(l+r)/2,b+35);
  }
  function stroke(c,f,X,Y,xcol,ycol,color,width){
   c.beginPath();f.samples.forEach((p,i)=>{if(i===0||f.breaks.has(i))c.moveTo(X(p[xcol]),Y(p[ycol]));else c.lineTo(X(p[xcol]),Y(p[ycol]));});
   c.strokeStyle=color;c.lineWidth=width;c.stroke();
  }
  function point(c,x,y,kind){
   c.beginPath();if(kind==='end'){c.moveTo(x,y-6);c.lineTo(x+6,y);c.lineTo(x,y+6);c.lineTo(x-6,y);c.closePath();}
   else c.arc(x,y,kind==='start'?6:4,0,2*Math.PI);
   c.fillStyle=kind==='start'?'#fcfcf8':kind==='end'?'#a94f29':'#185843';
   c.strokeStyle=kind==='start'?'#176c59':'#fff';c.lineWidth=1.8;c.fill();c.stroke();
  }
  function draw(){
   const s=flight.samples,last=s.at(-1);let lo=0,hi=s.length;
   while(lo<hi){const mid=(lo+hi)>>1;if(s[mid][0]<=elapsed)lo=mid+1;else hi=mid;}
   const i=Math.max(0,lo-1),p=s[i],gap=lo<s.length&&flight.breaks.has(lo)&&elapsed>=p[0]+framePeriod;
   updateCamera(i,gap);
   {
    const {c,w,h}=canvas('map'),scale=Math.min((w-65)/3.85,(h-64)/2.30),l=42+(w-65-3.85*scale)/2,t=24+(h-64-2.30*scale)/2;
    const r=l+3.85*scale,b=t+2.30*scale,X=x=>l+(x+.24)*scale,Y=y=>t+(1.00-y)*scale;
    c.fillStyle='#53645a';c.textAlign='left';c.fillText('Lateral Y (m)',l,14);
    grid(c,[l,r,t,b],[0,1,2,3],[-1,-.5,0,.5,1],X,Y,'Forward X (m)',String);
    if(overlay.checked)for(const f of flights)if(f!==flight)stroke(c,f,X,Y,1,2,'#d0d9cf',.8);
    stroke(c,flight,X,Y,1,2,'#19705c',2.4);point(c,X(0),Y(0),'start');point(c,X(last[1]),Y(last[2]),'end');
    if(!gap)point(c,X(p[1]),Y(p[2]),'current');
   }
   {
    const {c,w,h}=canvas('height'),l=42,r=w-14,t=10,b=h-40,lim=Math.ceil(maxTime()/5)*5;
    const X=x=>l+(r-l)*x/lim,Y=z=>b-(b-t)*(z-.45)/.12;
    const ticks=Array.from({length:lim/5+1},(_,j)=>j*5);grid(c,[l,r,t,b],ticks,[.46,.50,.54,.56],X,Y,'Elapsed time (s)',z=>z.toFixed(2));
    stroke(c,flight,X,Y,0,3,'#19705c',1.7);c.strokeStyle='#926b4f';c.lineWidth=1;c.beginPath();c.moveTo(X(elapsed),t);c.lineTo(X(elapsed),b);c.stroke();
    if(!gap)point(c,X(p[0]),Y(p[3]),'current');
   }
   slider.value=elapsed;byId('clock').value=elapsed.toFixed(1)+' / '+maxTime().toFixed(1)+' s';
   byId('reading').textContent=gap?'Gap in recording · position unavailable':'X '+p[1].toFixed(2)+' m     ·     Y '+p[2].toFixed(2)+' m     ·     Z '+p[3].toFixed(2)+' m';
  }
  function pause(){playing=false;cancelAnimationFrame(raf);play.textContent='Play';}
  function choose(){pause();flight=flights[select.selectedIndex];elapsed=0;slider.max=Math.ceil(maxTime()*1000)/1000;
   imageCache.clear();cameraIndex=null;
   const intervals=flight.samples.slice(1).map((p,i)=>p[0]-flight.samples[i][0]).sort((a,b)=>a-b);
   framePeriod=intervals[Math.floor(intervals.length/2)]||0;
   const last=flight.samples.at(-1),n=flight.gaps.length;
   byId('stats').textContent=maxTime().toFixed(1)+' s recorded   ·   '+last[1].toFixed(2)+' m net forward   ·   '+flight.samples.length+' positions'+(n?'   ·   '+n+' logged gaps':'');draw();}
  function frame(now){if(!playing)return;elapsed=Math.min((now-epoch)/1000,maxTime());draw();if(elapsed>=maxTime())pause();else raf=requestAnimationFrame(frame);}
  play.onclick=()=>{if(playing){pause();return;}if(elapsed>=maxTime())elapsed=0;playing=true;play.textContent='Pause';epoch=performance.now()-1000*elapsed;raf=requestAnimationFrame(frame);};
  slider.oninput=()=>{pause();elapsed=Math.min(Number(slider.value),maxTime());draw();};
  select.onchange=choose;overlay.onchange=draw;window.addEventListener('resize',draw);choose();
}

async function startViewer() {
  const status = document.getElementById('load-status');
  try {
    const flights = await Promise.all(Array.from({length: 38}, (_, i) => loadFlight(i + 1)));
    document.getElementById('viewer').hidden = false;
    showFlights(flights);
    status.hidden = true;
  } catch (error) {
    status.textContent = 'Restore the 38 course recordings in data/staff and open this page through the local server described in data/README.md. ' + error.message;
  }
}
startViewer();
