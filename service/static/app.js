"use strict";
const $ = id => document.getElementById(id);
const show = (id, yes) => { $(id).hidden = !yes; };
const labels = { background: "Фон", SIR_CIR: "SIR/CIR", CME_ICME: "CME/ICME" };
const rfTitle = "RF из статьи<sup>*</sup>";
const stageLabels = {...labels, event:"Событие", sheathless:"Без оболочки", sheath:"С оболочкой",
  non_mc:"Без признака MC", mc:"Есть признак MC", FF:"FF", FR:"FR"};
const colors = { background: "#53728b", SIR_CIR: "#007d73", CME_ICME: "#c65124" };
const fields = [["V", "V · км/с", "#245dad"], ["B", "B · нТл", "#008780"],
  ["Bz", "Bz · нТл", "#6f58ba"], ["Np", "Np · см⁻³", "#d06a26"], ["Tp", "Tp · К", "#526d88"]];
const fmt = t => new Date(t).toLocaleString("ru-RU", {timeZone:"UTC", year:"numeric",month:"2-digit",
  day:"2-digit",hour:"2-digit",minute:"2-digit"}).replace(",","");
const iso = t => new Date(t).toISOString();
const pct = n => (n*100).toFixed(1).replace(".",",")+"%";
function eventPct(score){
  if(score>0 && score<0.00001)return "&lt;0,001%";
  return score>0 && score<0.01?(100*score).toFixed(3).replace(".",",")+"%":pct(score);
}
const badge = label => '<span class="tag" style="--color:'+colors[label]+'">'+labels[label]+'</span>';
const detectionBadge = label => label==="background"?
  '<span class="tag" style="--color:'+colors.background+'">Ниже порога</span>':badge(label);
let analysis, examples, selected, report, offset=0, busy=false;
let periodSelection, plotShapes=[];
const limit=15;
let catalogMinutes=180;
const atHorizon=(row,entry)=>Date.parse(row.end)===Date.parse(entry.time)+catalogMinutes*60000;
const duration=m=>[m>=60?Math.floor(m/60)+" ч":"",m%60?m%60+" мин":""].filter(Boolean).join(" ");
function windowBounds(before,after){
  return duration(before)+" до отметки · "+duration(after)+" после";
}
function notify(text="", error=false){
  $("notice").textContent=text;
  $("notice").className=error?"error":"";
  show("notice",!!text);
}
async function request(path, data){
  const res=await fetch(path,data===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
  const body=await res.json();
  if(!res.ok){
    const detail=Array.isArray(body.detail)?body.detail[0].msg.replace("Value error, ",""):body.detail;
    throw new Error(detail || "Ошибка сервиса");
  }
  return body;
}
async function run(action){
  if(busy)return;
  busy=true;
  notify();
  document.querySelectorAll("button:not(:disabled)").forEach(b=>{b.dataset.lock=""; b.disabled=true;});
  try{await action();}
  catch(e){notify(e.message,true);window.scrollTo(0,0);}
  finally{
    busy=false;show("progress",false);
    document.querySelectorAll("[data-lock]").forEach(b=>{delete b.dataset.lock;b.disabled=false;});
    if(!$("journal").hidden) updatePages();
  }
}
function tab(name){
  for(const id of ["review","comparison","journal","research"])show(id,id===name);
  document.querySelectorAll("[data-tab]").forEach(b=>b.classList.toggle("selected",b.dataset.tab===name));
  if(name==="research"){
    window.history.replaceState(null,"","#experiments");
  }else if(name==="comparison" || ["#comparison","#li2020","#iter7","#experiments"].includes(location.hash)){
    window.history.replaceState(null,"",name==="comparison"?"#comparison":location.pathname+location.search);
  }
  window.scrollTo(0,0);
  if(name==="review" && $("plot").data)Plotly.Plots.resize($("plot"));
}
function scores(row,truth){
  $("window").textContent=fmt(row.start)+" – "+fmt(row.end)+" UTC";
  show("truth",!!truth);
  if(truth)$("truth").textContent="Разметка · "+labels[truth.label];
  function model(title,output,hierarchical){
    const stage=output.stages;
    const extra=stage?.subtypes;
    function bar(name,score,color,format=pct){
      return '<div class="bar"><span>'+name+'</span><div class="track"><div style="width:'+
        (100*score)+'%;background:'+color+'"></div></div><strong>'+format(score)+'</strong></div>';
    }
    let rows="";
    if(stage && hierarchical){
      rows=bar("Событие",stage.event_score,"#245dad",eventPct);
      if(stage.structure){
        rows+='<div class="step">Тип при наличии события</div>'+
          Object.entries(stage.structure).map(([k,p])=>bar(labels[k],p,colors[k])).join("");
      }
      if(extra?.sheath){
        rows+='<div class="step">Косвенные признаки ICME</div>'+
          bar("Оболочка",extra.sheath.scores.sheath,"#7456ab")+
          bar("Признак MC",extra.mc.scores.mc,"#7456ab");
      }
      if(extra?.sir_shock){
        rows+='<details><summary>FF / FR · мало данных</summary><p>Если есть ударная волна, экспериментальные оценки для её направления составляют '+
          pct(extra.sir_shock.scores.FF)+' (FF) и '+pct(extra.sir_shock.scores.FR)+' (FR). В тесте нет FR.</p></details>';
      }
    }else{
      rows=Object.keys(labels).map(k=>bar(labels[k],output.scores[k],colors[k])).join("");
    }
    const tag=stage && hierarchical?detectionBadge(output.label):badge(output.label);
    return '<div class="model"><div class="modelTitle">'+title+tag+'</div>'+
      rows+'</div>';
  }
  $("scores").innerHTML=model("iter7_full",row.transformer,true)+model(rfTitle,row.forest,false);
  $("note").textContent=row.transformer.stages?
    (row.transformer.stages.is_event?
      "Порог события 42% пройден. Тип и подтипы — оценки модели. Границы события требуют проверки.":
      "Оценка ниже 42% означает класс «Фон» в этом окне. Быстрый поток мог начаться раньше и продолжаться сейчас."):
    "Архивная запись. Сохранены только оценки трёх классов.";
}
function selectedShapes(row,first){
  if(!row)return plotShapes;
  const start=iso(Math.max(Date.parse(first),Date.parse(row.start))).slice(0,19);
  const end=iso(row.end).slice(0,19);
  const shape={xref:"x",yref:"paper",y0:0,y1:1};
  return [...plotShapes,
    {...shape,type:"rect",layer:"below",x0:start,x1:end,fillcolor:"#245dad",opacity:.09,line:{width:0}},
    {...shape,type:"line",x0:end,x1:end,line:{color:"#245dad",width:1.6}}];
}
function chart(points,events=[],mark=null,onSelect=null,catalog=[],active=null){
  const times=points.map(p=>p.time);
  const x=times.map(t=>iso(t).slice(0,19));
  const options={showlegend:false,margin:{l:65,r:17,t:24,b:36},paper_bgcolor:"white",plot_bgcolor:"white",
    font:{family:"Arial, sans-serif",color:"#536d81",size:11},hovermode:"x unified",dragmode:"zoom",
    xaxis:{type:"date",gridcolor:"#edf1f3",tickformat: (Date.parse(times.at(-1))-Date.parse(times[0]))>86400000?"%d.%m<br>%H:%M":"%H:%M",
      hoverformat:"%d.%m.%Y %H:%M",nticks:innerWidth<600?4:8,anchor:"y5"},
    annotations:[],shapes:[]};
  const lines=fields.map(([key,title,color],i)=>{
    const n=i?i+1:"",top=1-i*.207;
    options["yaxis"+n]={domain:[top-.157,top],gridcolor:"#edf1f3",nticks:3,zerolinecolor:"#d4dfe6",
      fixedrange:true,tickformat:".3~s"};
    options.annotations.push({text:"<b>"+title+"</b>",xref:"paper",yref:"paper",x:0,y:top,yanchor:"bottom",
      font:{size:12,color},showarrow:false});
    return {type:"scatter",mode:"lines",name:title,x,y:points.map(p=>p[key]),yaxis:"y"+n,
      line:{color,width:1.55},hovertemplate:"%{y:.3~f}<extra>"+title+"</extra>",connectgaps:false};
  });
  const bands=events.map(e=>{
    const first=Date.parse(e.first), stop=Math.min(Date.parse(e.last)+1800000,Date.parse(times.at(-1)));
    return {type:"rect",xref:"x",yref:"paper",layer:"below",
      x0:iso(first).slice(0,19),x1:iso(stop).slice(0,19),y0:0,y1:1,
      fillcolor:colors[e.label],opacity:.14,line:{color:colors[e.label],width:first===stop?4:0}};
  });
  options.shapes=bands;
  for (const entry of catalog) {
    const time=iso(entry.time).slice(0,19);
    options.shapes.push({type:"line",xref:"x",yref:"paper",x0:time,x1:time,y0:0,y1:1,
      line:{dash:"dot",width:1.6,color:"#172e42"}});
  }
  if(mark)options.shapes.push({type:"line",xref:"x",yref:"paper",x0:mark,x1:mark,y0:0,y1:1,line:{dash:"dot",width:1.5,color:"#bf5a29"}});
  plotShapes=options.shapes;
  if(active)options.shapes=selectedShapes(active,times[0]);
  const plot=$("plot");
  Plotly.purge(plot);
  Plotly.newPlot(plot,lines,options,{responsive:true,displayModeBar:false,scrollZoom:false,doubleClick:"reset"});
  if(onSelect)plot.on("plotly_click",e=>onSelect(Date.parse(times[e.points[0].pointNumber])));
  $("hint").textContent=onSelect?"Нажмите на график, чтобы выбрать последнее завершённое окно к этому моменту. Синим выделен видимый участок окна, линия справа отмечает его конец. Бирюзовые и оранжевые полосы показывают срабатывания SIR/CIR и CME/ICME. Выделите участок для увеличения.":(mark?"Пунктир отмечает опорное время. ":"")+"Выделите участок для увеличения.";
}
function sliceTable(data,mode){
  choices("alignment",[["same_end","Один конец окна"],["same_start","Одно начало окна"]],mode,m=>sliceTable(data,m));
  $("sliceMethod").textContent=mode==="same_end"?
    "Сравниваем последние 2–5 часов на один момент. С длиной окна меняется и предполагаемое время перехода.":
    "Фиксируем начало и опорное время. Добавляем от 0 до 180 минут измерений после этой отметки.";
  $("sliceRows").innerHTML=data[mode].map(s=>{
    const stage=s.transformer?.stages;
    const type=stage?.structure;
    const cells=[duration(120+s.minutes_after),fmt(s.start),fmt(s.reference),fmt(s.end),
      stage?eventPct(stage.event_score):"Мало данных",
      stage?detectionBadge(s.transformer.label):"—",
      type?"SIR/CIR "+pct(type.SIR_CIR)+" · CME/ICME "+pct(type.CME_ICME):"—"];
    return "<tr>"+cells.map(value=>"<td>"+value+"</td>").join("")+"</tr>";
  }).join("");
}
function slice(row,truth=null){
  tab("review");
  selected=truth;
  show("log",!!truth);
  show("detections",false);show("catalogPanel",false);
  show("stepWindow",false);
  show("slices",!!row.slices);
  if(row.slices)sliceTable(row.slices,truth?"same_start":"same_end");
  show("back",!!analysis);
  $("source").textContent=truth?"Тестовый пример · Wind":"Сохранённое окно · "+row.source;
  $("period").textContent=fmt(row.start)+" – "+fmt(row.end)+" UTC";
  const reference=row.source==="Wind-demo" && analysis?.catalog?.find(e=>atHorizon(row,e));
  scores(row,truth || reference);
  const points=row.samples.map(([B,bx,by,Bz,Np,V,vx,vy,vz,Tp],i)=>({time:iso(Date.parse(row.start)+60000*i),B,Bz,Np,V,Tp}));
  const mark=truth?points[120].time:reference?.time;
  chart(points,[],mark?iso(mark).slice(0,19):null);
  document.querySelectorAll("#examples button").forEach(b=>b.classList.toggle("active",b.dataset.id===truth?.id));
}
async function demo(item){
  const path="/examples/"+encodeURIComponent(item.id);
  const [windowData,result]=await Promise.all([request(path),request(path+"/preview")]);
  slice({...windowData,...result,end:iso(Date.parse(windowData.start)+18000000)},item);
}
function detailsButton(id,title="Открыть срез ↗"){
  return '<button class="link" data-detail="'+id+'">'+title+'</button>';
}
function completedWindow(rows,time){
  // Rows are sorted by end. Never jump across a missing half-hour.
  return rows.findLast(row=>{
    const lag=time-Date.parse(row.end);
    return lag>=0 && lag<1800000;
  });
}
function periodView(){
  const a=analysis;
  selected=null;
  show("log",false);show("back",false);show("detections",true);show("slices",false);
  $("source").textContent={"Wind":"NASA · Wind","Wind-demo":"Демо · Wind · локальные данные","SOLAR-1":"NOAA · SOLAR-1"}[a.source];
  const catalog=a.catalog || [];
  show("catalogPanel",catalog.length>0);
  if(catalog.length){
    choices("catalogHorizon",[30,60,120,180].map(m=>[m,"+"+m+" мин"]),catalogMinutes,
      m=>{catalogMinutes=m;periodSelection=null;periodView();});
    $("catalogWindow").textContent=windowBounds(300-catalogMinutes,catalogMinutes);
  }
  $("catalog").innerHTML=catalog.map(entry=>{
    const row=a.predictions.find(r=>atHorizon(r,entry));
    const cells=row?"<td>"+badge(row.transformer.label)+"</td><td>"+badge(row.forest.label)+"</td><td>"+detailsButton(row.id)+"</td>":
      '<td colspan="3">Полное окно недоступно</td>';
    return "<tr><td>"+fmt(entry.time)+"</td><td>"+badge(entry.label)+"</td>"+cells+"</tr>";
  }).join("");
  $("period").textContent=fmt(a.start)+" – "+fmt(a.end)+" UTC";
  $("coverage").textContent="Окон "+a.predictions.length+" · Новых "+a.added+" · Пропущено "+a.skipped;
  $("events").innerHTML=a.events.map(e=>"<tr><td>"+fmt(e.first)+"</td><td>"+fmt(e.last)+"</td><td>"+badge(e.label)+
    "</td><td>"+e.count+"</td><td>"+detailsButton(e.id)+"</td></tr>").join("")||'<tr><td colspan="5">Модель не обнаружила событий в обработанных окнах.</td></tr>';
  document.querySelectorAll("#examples button").forEach(b=>b.classList.remove("active"));
  const choose=(row,updatePlot=true)=>{
    periodSelection=row?.id;
    if(updatePlot)Plotly.relayout("plot",{shapes:selectedShapes(row,a.start)});
    show("stepWindow",!!row);
    if(!row){
      show("truth",false);
      $("window").textContent="Нет завершённого окна";
      $("scores").innerHTML="";
      $("note").textContent="Недостаточно данных для оценки за пять часов к выбранному времени.";
      return;
    }
    const index=a.predictions.indexOf(row);
    show("earlier",index>0);show("later",index<a.predictions.length-1);
    $("earlier").onclick=()=>choose(a.predictions[index-1]);
    $("later").onclick=()=>choose(a.predictions[index+1]);
    scores(row,catalog.find(e=>atHorizon(row,e)));
    $("note").insertAdjacentHTML("beforeend","<br>"+detailsButton(row.id,"Открыть срез и сравнить окна ↗"));
  };
  const firstExample=a.predictions.find(r=>catalog.some(e=>atHorizon(r,e)));
  const active=a.predictions.find(r=>r.id===periodSelection) || firstExample || a.predictions.at(-1);
  choose(active,false);
  chart(a.points,a.events,null,t=>{
    if(!busy)choose(completedWindow(a.predictions,t));
  },catalog,active);
  if(a.skipped)notify("Пропущено окон из-за неполных измерений — "+a.skipped+" из "+(a.skipped+a.predictions.length)+". Последнее обработанное окно заканчивается "+fmt(a.predictions.at(-1).end)+" UTC.");
}
async function analyze(params){
  show("progress",true);
  analysis=await request("/analyze",params);
  periodSelection=null;
  periodView();
}
function updatePages(){
  $("prev").disabled=offset===0;
  $("next").disabled=offset+limit>=Number($("count").dataset.total);
}
async function historyView(){
  const query=new URLSearchParams({limit,offset});
  if($("filter").value)query.set("label",$("filter").value);
  if($("origin").value)query.set("source",$("origin").value);
  const {items,total}=await request("/history?"+query);
  $("rows").innerHTML=items.map(r=>"<tr><td>"+fmt(r.end)+"</td><td>"+r.source+"</td><td>"+badge(r.transformer.label)+
    "</td><td>"+badge(r.forest.label)+"</td><td>"+detailsButton(r.id)+"</td></tr>").join("")||
    '<tr><td colspan="5">Нет записей. Запустите анализ на странице обзора или измените фильтры.</td></tr>';
  $("count").dataset.total=total;
  $("count").textContent=total?(offset+1)+"–"+(offset+items.length)+" из "+total:"0 записей";
}
function choices(id,items,selected,change){
  $(id).replaceChildren(...items.map(([value,title])=>{
    const btn=document.createElement("button");
    btn.textContent=title;
    if(value===selected)btn.className="primary";
    btn.setAttribute("aria-pressed",String(value===selected));
    btn.onclick=()=>change(value);
    return btn;
  }));
}
function comparison(row,task="objectness"){
  const filtered=$("serviceOnly").checked;
  $("serviceOnly").onchange=()=>comparison(row,task);
  const data=filtered?row.filtered:row;
  const stages=data.stages;
  const full={...data,labels:report.labels};
  $("size").textContent="Wind · "+data.test_size+" окон · +"+row.minutes+" мин";
  $("before").style.width=(-100*row.start_minutes/report.window_minutes)+"%";
  $("after").style.width=(100*row.minutes/report.window_minutes)+"%";
  $("windowBounds").textContent=windowBounds(-row.start_minutes,row.minutes);
  $("coverageNote").textContent=filtered?
    "Состав выборки одинаков для всех сдвигов. В неё входит "+data.test_size+" из "+report.test_size+" примеров.":
    "Включены все "+report.test_size+" примеров, в том числе с пропусками. Проверку сервиса при этом сдвиге проходят "+row.eligible_count+".";
  choices("horizon",report.results.map(r=>[r,"+"+r.minutes+" мин"]),row,r=>comparison(r,task));
  const shared=[["Фон или событие",stages.objectness],["SIR/CIR или CME/ICME",stages.structure],["Итог по трём классам",full]];
  $("metrics").innerHTML=shared.map(([title,stage])=>{
    const a=stage.transformer.balanced_accuracy,b=stage.forest.balanced_accuracy;
    const delta=((a-b)*100).toFixed(2).replace(".",",");
    const cell=(value,best)=>'<td class="'+(best?"good":"")+'">'+pct(value)+'</td>';
    return "<tr><td>"+title+"</td><td>"+stage.test_size+"</td>"+cell(a,a>b)+cell(b,b>a)+
      "<td>"+(a>b?"+":"")+delta+"</td></tr>";
  }).join("");
  const obj=stages.objectness, t=obj.transformer.confusion, f=obj.forest.confusion;
  $("detectionSummary").textContent="Из "+obj.support.event+" событий iter7_full обнаружил "+t[1][1]+
    ", RF — "+f[1][1]+". Ложных тревог у моделей соответственно "+t[0][1]+" и "+f[0][1]+".";
  $("subtypes").innerHTML=[["ICME · оболочка",stages.sheath],["ICME · магнитное облако",stages.mc],["SIR · направление удара",stages.sir_shock]].map(([title,s])=>{
    const support=s.labels.map(k=>stageLabels[k]+" "+s.support[k]).join(" · ");
    const m=s.transformer;
    return "<tr><td>"+title+"</td><td>"+support+"</td>"+(m?"<td>"+pct(m.balanced_accuracy)+"</td><td>"+pct(m.macro_f1)+"</td>":
      '<td colspan="2">Недостаточно данных</td>')+"</tr>";
  }).join("");
  choices("task",[["objectness","Обнаружение"],["structure","Тип события"],["overall","Три класса"],["sheath","Оболочка"],["mc","Признак MC"]],task,k=>comparison(row,k));
  const view=task==="overall"?full:stages[task];
  const models=[["iter7_full",view.transformer],[rfTitle,view.forest]].filter(([,m])=>m);
  const detection=task==="objectness";
  const headers=["Модель","Balanced Accuracy","Macro F1",...view.labels.map(k=>"Recall · "+stageLabels[k])];
  if(detection) headers.push("Precision · Событие","F1 · Событие");
  $("metricHead").innerHTML="<tr>"+headers.map(h=>"<th>"+h+"</th>").join("")+"</tr>";
  $("metricDetail").innerHTML=models.map(([title,m])=>{
    const numbers=[m.balanced_accuracy,m.macro_f1,...view.labels.map(k=>m.recall[k])];
    if(detection) numbers.push(m.event_precision,m.event_f1);
    return "<tr><td>"+title+"</td>"+numbers.map(v=>"<td>"+pct(v)+"</td>").join("")+"</tr>";
  }).join("");
  $("taskNote").textContent={
    objectness:"Используем решение сервиса. У iter7_full порог события 42%. Для RF событием считаем любой итоговый ответ кроме фона.",
    structure:"У RF сравниваем доли голосов за два типа события, исключив фон. При равенстве выбираем SIR/CIR. Число таких окон — "+stages.structure.forest_ties+".",
    overall:"На каждом окне сравниваем итоговый ответ с одним из трёх классов разметки.",
    sheath:"Оценка на всех размеченных ICME, независимо от срабатывания детектора. Положительная метка означает, что начала ICME и магнитного препятствия различаются.",
    mc:"Оценка на всех размеченных ICME. Положительная метка означает среднее поле выше 9 нТл или максимум выше 14 нТл."
  }[task];
  $("matrices").innerHTML=models.map(([title,m])=>'<article class="card list"><h2>'+title+'</h2><div class="scroll"><table><thead><tr><th>Факт ↓</th>'+
    view.labels.map(l=>"<th>"+stageLabels[l]+"</th>").join("")+"</tr></thead><tbody>"+m.confusion.map((r,i)=>"<tr><th>"+stageLabels[view.labels[i]]+"</th>"+
    r.map((v,j)=>'<td class="'+(i===j?"good":"")+'">'+v+"</td>").join("")+"</tr>").join("")+"</tbody></table></div></article>").join("");
}
function paperView(){
  const p=report.li2020;
  $("size").textContent="OMNI · "+p.sample_count+" наблюдений";
  $("paperProtocol").textContent="Использованы восемь признаков из таблицы 3 и "+p.runs+
    " случайных разбиений исходной выборки авторов. В каждом запуске 75% данных отведено на обучение, 25% — на тест.";
  $("paperResults").innerHTML=[["В статье",p.published],["Повторный расчёт",p.reproduced]].map(([name,v])=>
    "<tr><td>"+name+"</td><td>"+pct(v.accuracy)+"</td><td>"+v.hkss.toFixed(3).replace(".",",")+"</td>"+
    ["CHOP","SBP","SRRP","EJECT"].map(key=>"<td>"+pct(v.per_class[key])+"</td>").join("")+"</tr>").join("");
  $("paperSettings").textContent="Средняя Accuracy в повторном расчёте — "+(p.reproduced.accuracy*100).toFixed(2).replace(".",",")+
    "%. Стандартное отклонение — "+(p.std.accuracy*100).toFixed(2).replace(".",",")+
    " п. п. Для воспроизводимости выбраны "+p.trees+" деревьев и начальное значение генератора "+p.seed+". Эти параметры в статье не указаны.";
}
let windowReport;
const modelName=name=>name==="RF_Wind"?rfTitle:name;
const signedMinutes=m=>(m>0?"+":"")+String(m).replace("-","−");
function iterView(dataset="wind_test",mode="prefix",end=30){
  const extra=dataset==="additional";
  const subset=$("iterClean").checked?"common":"all";
  const metric=$("iterMetric").value;
  const rows=windowReport.filter(r=>r.dataset===dataset && r.subset===subset && r.mode===mode);
  const names=extra?["iter7_full","iter7_v2","RF_Wind"]:["iter7_full","RF_Wind"];
  const offsets=[...new Set(rows.map(r=>r.end))];
  if(!offsets.includes(end))end=-1;
  const sample=rows[0];
  $("size").textContent="Wind · "+sample.n+" окон · "+sample.events+" событий";
  choices("datasets",[["wind_test","Тест iter7_full"],["additional","Общий тест с iter7_v2"]],dataset,d=>iterView(d,mode,end));
  choices("windows",[["prefix","Начало за 2 часа"],["rolling","Скользящее окно · 5 ч"]],mode,m=>iterView(dataset,m,end));
  $("iterClean").onchange=$("iterMetric").onchange=()=>iterView(dataset,mode,end);
  $("iterSample").textContent=(extra?
    "Дополнительные окна из расширенного каталога без пересечений по времени с исходными окнами обучения. Разметка и доли классов отличаются от основного теста. ":
    "Исходный тест iter7_full и RF на данных Wind. У iter7_v2 другое разбиение, поэтому для него предусмотрен отдельный общий тест. ")+
    "Фон — "+(sample.n-sample.events)+", SIR/CIR — "+sample.sir+", CME/ICME — "+(sample.events-sample.sir)+".";
  $("iterMethod").textContent=mode==="prefix"?
    "Так же, как при обучении, начало зафиксировано на −120 мин. Здесь признаки вычисляются только по видимым данным. Для выбора начала нужна каталожная отметка.":
    "На каждом шаге доступны последние пять часов измерений. Для инференса время события не требуется.";
  $("iterHead").innerHTML="<tr><th>Конец, мин</th><th>Интервал, мин</th>"+names.map(n=>"<th>"+modelName(n)+"</th>").join("")+"</tr>";
  const at=t=>names.map(name=>rows.find(r=>r.end===t && r.model===name));
  const counts=(n,total)=>n+" / "+total;
  function value(r){
    if(metric==="false_alarms")return r.false_alarms;
    return (r[metric]*100).toFixed(2).replace(".",",")+"%";
  }
  $("iterBody").replaceChildren(...offsets.map(t=>{
    const selected=at(t);
    const values=selected.map(r=>r[metric]);
    const best=metric==="false_alarms"?Math.min(...values):Math.max(...values);
    const tr=document.createElement("tr");
    tr.innerHTML='<td><button class="link" aria-pressed="'+(t===end)+'">'+signedMinutes(t)+' мин</button></td><td>['+
      signedMinutes(selected[0].start)+", "+signedMinutes(t)+"]</td>"+
      selected.map(r=>'<td class="'+(r[metric]===best?"good":"")+'">'+value(r)+'</td>').join("");
    tr.onclick=()=>iterView(dataset,mode,t);
    return tr;
  }));
  $("iterTitle").textContent="Срез на "+signedMinutes(end)+" мин";
  $("iterCounts").innerHTML=at(end).map(r=>{
    const icme=r.events-r.sir;
    const numbers=[counts(r.detected,r.events),counts(r.false_alarms,r.n-r.events),
      counts(Math.round(r.sir_recall*r.sir),r.sir),counts(Math.round(r.icme_recall*icme),icme),pct(r.event_f1),pct(r.macro_f1)];
    return "<tr><td>"+modelName(r.model)+"</td>"+numbers.map(n=>"<td>"+n+"</td>").join("")+"</tr>";
  }).join("");
}
function experiment(key){
  choices("experiments",[["comparison","Скользящее окно · Wind"],["iter7","Версии iter7 · до и после"],["li2020","Random Forest · Li et al. (2020)"]],key,experiment);
  show("windPanel",key==="comparison");
  show("paperPanel",key==="li2020");
  show("iterPanel",key==="iter7");
  window.history.replaceState(null,"","#"+key);
  if(key==="li2020")paperView();
  else if(key==="iter7")iterView();
  else comparison(report.results.at(-1));
}
async function showComparison(key="comparison"){
  [report,windowReport]=await Promise.all([request("/models/compare"),request("/models/windows")]);
  experiment(key);
}
const researchLimit=8;
let researchOffset=0, researchId="wind-retrained";
function renderResearchTable(headers,body){
  function row(values,tag){
    const tr=document.createElement("tr");
    for(const text of values){
      const cell=document.createElement(tag);
      cell.textContent=text;
      tr.append(cell);
    }
    return tr;
  }
  $("researchHead").replaceChildren(row(headers,"th"));
  $("researchBody").replaceChildren(...body.map(values=>row(values,"td")));
}
function researchGraph(series,axis,percent=true){
  const palette=["#245dad","#c65124","#008780"];
  const layout={height:275,margin:{l:55,r:22,t:40,b:46},
    font:{family:"Arial, sans-serif",color:"#536d81",size:12},
    hovermode:"x unified",legend:{orientation:"h",x:0,y:1.2},
    xaxis:{title:{text:axis},gridcolor:"#edf1f3",tickvals:series[0].x},
    yaxis:{gridcolor:"#edf1f3",rangemode:"tozero",tickformat:percent?".0%":".2f"}};
  const traces=series.map((item,i)=>({...item,type:"scatter",mode:"lines+markers",
    line:{color:palette[i],width:2.5},marker:{size:7},hovertemplate:percent?"%{y:.2%}":"%{y:.3f}"}));
  Plotly.react("researchPlot",traces,layout,{responsive:true,displayModeBar:false});
}
function renderResearch(result,view){
  const {experiment:info,metrics:m}=result, p=info.parameters;
  $("researchTitle").textContent=info.title;
  $("researchJson").href="/experiments/"+encodeURIComponent(info.id)+"/metrics";
  const meta=[info.dataset,info.dataset_version];
  if(p.train_size)meta.push("Обучение "+p.train_size,"Валидация "+p.validation_size,"Тест "+p.sample_count);
  else if(p.sample_count)meta.push(p.sample_count+" наблюдений");
  if(p.best_epoch)meta.push("Выбрана эпоха "+p.best_epoch+" из "+p.epochs);
  if(p.runs)meta.push(p.runs+" запусков");
  for(const [name,value] of Object.entries(p.thresholds))meta.push(name+" · порог "+pct(value));
  $("researchMeta").textContent=meta.join(" · ");
  $("researchProtocol").textContent=p.protocol;
  $("researchSource").textContent="Источник · "+p.source+" · "+info.id;
  const tabs=m.sections.map((sec,i)=>[i,sec.title]);
  if(m.windows.length)tabs.push(["event_f1","F1 события"],["overall_ba","BA трёх классов"],["macro_f1","Macro F1"]);
  if(m.epochs.length)tabs.push(["epochs","По эпохам"]);
  if(m.paper)tabs.push(["paper","Результаты OMNI"]);
  view??=tabs[0][0];
  choices("researchControls",tabs,view,v=>renderResearch(result,v));
  show("researchControls",tabs.length>1);
  show("researchPlot",typeof view==="string" && view!=="paper");
  if(typeof view==="number"){
    const section=m.sections[view];
    $("researchProtocol").textContent=p.protocol+" "+section.note;
    renderResearchTable(section.columns,section.rows);
  }else if(view==="epochs"){
    const e=m.epochs, val=e[0].validation_event_f1!=null;
    const second=val?"F1 события · валидация":"Энтропия учителя";
    const field=val?"validation_event_f1":"teacher_entropy";
    researchGraph([["Функция потерь","loss"],[second,field]].map(([name,key])=>
      ({name,x:e.map(r=>r.epoch),y:e.map(r=>r[key])})),"Эпоха",false);
    renderResearchTable(["Эпоха","Функция потерь",second],e.map(r=>[
      r.epoch===p.best_epoch?r.epoch+" · выбрана":r.epoch,r.loss.toFixed(4),val?pct(r[field]):r[field].toFixed(4)]));
  }else if(view==="paper"){
    const paper=m.paper;
    renderResearchTable(["Результат","Accuracy","HKSS","CHOP","SBP","SRRP","EJECT"],
      [["В статье",paper.published],["Повторный расчёт",paper.reproduced]].map(([name,v])=>
        [name,pct(v.accuracy),v.hkss.toFixed(3),...["CHOP","SBP","SRRP","EJECT"].map(k=>pct(v.per_class[k]))]));
  }else{
    const rows=m.windows.filter(r=>r.subset==="all");
    researchGraph(p.models.map(name=>{
      const values=rows.filter(r=>r.model===name);
      return {name,x:values.map(r=>r.end),y:values.map(r=>r[view])};
    }),"Минуты относительно отметки");
    renderResearchTable(["Срез","Модель","Найдено","Ложные тревоги","F1 события","BA · 3 класса","Macro F1"],
      rows.map(r=>[signedMinutes(r.end)+" мин",r.model,r.detected+" / "+r.events,r.false_alarms,pct(r.event_f1),pct(r.overall_ba),pct(r.macro_f1)]));
  }
}
async function loadResearch(){
  const query=new URLSearchParams({limit:researchLimit,offset:researchOffset});
  if($("researchDataset").value)query.set("dataset",$("researchDataset").value);
  const {total,items}=await request("/experiments?"+query);
  if(!items.length && total && researchOffset){researchOffset=0;return loadResearch();}
  $("researchCount").textContent=total?(researchOffset+1)+"–"+(researchOffset+items.length)+" из "+total:"Нет записей";
  show("researchPrev",researchOffset>0);
  show("researchNext",researchOffset+items.length<total);
  show("researchDetail",!!items.length);
  if(!items.some(r=>r.id===researchId))researchId=items[0]?.id;
  async function select(id){
    const data=await request("/experiments/"+encodeURIComponent(id)+"/metrics");
    researchId=id;
    for(const b of $("researchList").children)b.setAttribute("aria-pressed",String(b.dataset.key===id));
    renderResearch(data);
  }
  $("researchList").replaceChildren(...items.map(item=>{
    const button=document.createElement("button"), note=document.createElement("small");
    button.textContent=item.title;
    button.dataset.key=item.id;
    note.textContent=item.dataset+" · "+(item.builtin?"Архив":"Свой запуск")+" · "+(item.status==="completed"?"Завершён":item.status);
    button.append(note);
    button.onclick=()=>run(()=>select(item.id));
    return button;
  }));
  if(items.length)await select(researchId);
}
$("researchDataset").onchange=$("refreshResearch").onclick=()=>run(()=>{researchOffset=0;return loadResearch();});
$("researchPrev").onclick=()=>run(()=>{researchOffset=Math.max(0,researchOffset-researchLimit);return loadResearch();});
$("researchNext").onclick=()=>run(()=>{researchOffset+=researchLimit;return loadResearch();});
function toggleThreshold(open){
  show("thresholdForm",open);
  $("newResearch").setAttribute("aria-expanded",String(open));
  if(!open)$("researchPassword").value="";
}
$("newResearch").onclick=()=>toggleThreshold($("thresholdForm").hidden);
$("thresholdForm").onsubmit=e=>{
  e.preventDefault();
  run(async()=>{
    const body=new URLSearchParams({username:"admin",password:$("researchPassword").value});
    $("researchPassword").value="";
    const login=await fetch("/auth/token",{method:"POST",body});
    if(!login.ok)throw new Error("Не удалось войти. Проверьте пароль администратора.");
    const {access_token}=await login.json();
    const response=await fetch("/experiments",{method:"POST",headers:{"Content-Type":"application/json",Authorization:"Bearer "+access_token},
      body:JSON.stringify({threshold:Number($("threshold").value)/100})});
    if(!response.ok)throw new Error("Не удалось сохранить эксперимент. Проверьте порог и доступ.");
    const saved=await response.json();
    researchId=saved.experiment.id;
    researchOffset=0;
    $("researchDataset").value="Wind";
    toggleThreshold(false);
    await loadResearch();
    notify("Эксперимент сохранён. Основные настройки модели остались прежними.");
  });
};
document.querySelectorAll("[data-tab]").forEach(b=>b.onclick=()=>run(async()=>{
  tab(b.dataset.tab);
  if(b.dataset.tab==="journal"){offset=0;await historyView();}
  if(b.dataset.tab==="comparison")await showComparison();
  if(b.dataset.tab==="research")await loadResearch();
}));
$("showIcme").onclick=()=>run(()=>demo(examples.find(i=>i.label==="CME_ICME")));
$("reset").onclick=()=>Plotly.relayout("plot",{"xaxis.autorange":true});
$("rangeToggle").onclick=()=>{
  show("range",$("range").hidden);
  $("rangeToggle").setAttribute("aria-expanded",String(!$("range").hidden));
};
function dateDefaults(){
  const local=$("dataset").value==="demo";
  $("start").min=$("end").min=local?"2016-03-06":"1995-01-01";
  $("start").max=$("end").max=$("end").value=local?"2016-03-12":iso(Date.now()).slice(0,10);
  $("start").value=local?"2016-03-06":iso(Date.now()-6*86400000).slice(0,10);
}
$("dataset").onchange=dateDefaults;
dateDefaults();
$("range").onsubmit=e=>{
  e.preventDefault();
  run(()=>analyze({start:$("start").value,end:$("end").value,demo:$("dataset").value==="demo"}));
};
function loadWeek(local){
  $("dataset").value=local?"demo":"archive";
  dateDefaults();
  return run(()=>analyze(local?{demo:true}:{}));
}
$("week").onclick=()=>loadWeek(false);
$("demoWeek").onclick=()=>loadWeek(true);
$("back").onclick=()=>run(periodView);
$("log").onclick=()=>run(async()=>{
  const item=await request("/forward",await request("/examples/"+encodeURIComponent(selected.id)));
  notify("Записано в историю · № "+item.id);
  show("log",false);
});
$("next").onclick=()=>run(()=>{offset+=limit;return historyView();});
$("prev").onclick=()=>run(()=>{offset=Math.max(0,offset-limit);return historyView();});
$("refresh").onclick=$("filter").onchange=$("origin").onchange=()=>run(()=>{offset=0;return historyView();});
document.addEventListener("click",e=>{
  const id=e.target.closest("[data-detail]")?.dataset.detail;
  if(id)run(async()=>slice(await request("/history/"+id)));
});
run(async()=>{
  examples=await request("/examples");
  for(const item of examples){
    const btn=document.createElement("button");
    btn.innerHTML=fmt(Date.parse(item.start)+7200000)+" "+badge(item.label);
    btn.dataset.id=item.id;
    btn.onclick=()=>run(()=>demo(item));
    $("examples").append(btn);
  }
  const openComparison=location.hash.slice(1);
  const last = await fetch("/current");
  if (last.ok) slice(await last.json());
  else await demo(examples.find(i=>i.label==="SIR_CIR"));
  if(openComparison==="experiments"){tab("research");await loadResearch();}
  if(["comparison","li2020","iter7"].includes(openComparison)){tab("comparison");await showComparison(openComparison);}
});
