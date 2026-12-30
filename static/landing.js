(function(){
  "use strict";
  var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------- ticker ---------- */
  var items = ["XGBoost","LightGBM","CatBoost","Random Forest","Ridge","Quantile regression","Conformal calibration","SHAP effects","Out-of-distribution warnings","CSV batch","Rent vs buy","FastAPI"];
  var half = items.map(function(t,i){ return (i%3===0 ? "<b>"+t+"</b>" : t) + " &nbsp;·&nbsp; "; }).join("");
  document.getElementById("ticker").innerHTML = half + half;

  /* ---------- feature rows ---------- */
  var features = [
    {name:"Two markets, two feature sets", body:"<strong>India and the US are modelled separately</strong>, each with region-appropriate features and its own synthetic dataset — because a price driver in Chennai is not a price driver in Denver. Flip the toggle in the demo and the currency, baselines and coverage all follow.", tags:["India ₹","US $","Region features"]},
    {name:"A calibrated 80% interval", body:"Every estimate ships with a band, not just a point. <strong>Quantile models sketch the spread and conformal calibration corrects it</strong>, so the interval contains the true price about 80% of the time — 82.4% on synthetic India data, 79.7% on synthetic US data.", tags:["Quantile","Conformal","80% target"]},
    {name:"SHAP % effects", body:"No black box shrug. Each prediction breaks down into <strong>per-input percentage effects</strong> — area pushed it up this much, age pulled it down that much — so you can argue with the number intelligently.", tags:["Explainability","Per-input %"]},
    {name:"Out-of-distribution warnings", body:"Feed it a mansion in a village or a 40-year-old studio and it says so. Inputs outside the training range raise a warning instead of passing in silence. Try the slider extremes above.", tags:["OOD detection","Wider band","No false precision"]},
    {name:"CSV batch pricing", body:"One home at a time is a demo; a spreadsheet is a workflow. <strong>Upload a CSV and price the whole list</strong> — estimate, interval and warnings for every row.", tags:["Batch","CSV in / out"]},
    {name:"Side-by-side comparison", body:"Put two homes next to each other and compare <strong>estimates, intervals and SHAP drivers</strong> — including whether their bands even overlap before you declare a winner.", tags:["Compare","Interval overlap"]},
    {name:"Rent-vs-buy scenarios", body:"The estimate feeds <strong>rent-versus-buy scenarios</strong>: what the same money does as rent over time versus as a purchase at the predicted price, across the interval rather than a single rosy number.", tags:["Scenarios","Rent vs buy"]},
    {name:"Stacked ensemble, FastAPI service", body:"<strong>XGBoost, LightGBM, CatBoost, Random Forest and Ridge</strong>, stacked by a meta-learner per market, with quantile/conformal calibration on top — all served through a <strong>FastAPI</strong> backend the UI (and your CSV) talks to.", tags:["XGBoost","LightGBM","CatBoost","Random Forest","Ridge","FastAPI"]}
  ];
  var list = document.getElementById("feature-list");
  features.forEach(function(f,i){
    var wrap = document.createElement("div");
    wrap.className = "feature reveal";
    var num = ("0"+(i+1)).slice(-2);
    wrap.innerHTML =
      '<button type="button" aria-expanded="false">' +
        '<span class="idx">'+num+'</span>' +
        '<span class="fname">'+f.name+'</span>' +
        '<span class="plus" aria-hidden="true">+</span>' +
      '</button>' +
      '<div class="feature-panel"><p>'+f.body+'</p><div class="tags">' +
        f.tags.map(function(t){return "<span>"+t+"</span>";}).join("") +
      '</div></div>';
    var btn = wrap.querySelector("button");
    btn.addEventListener("click", function(){
      var open = wrap.classList.toggle("open");
      btn.setAttribute("aria-expanded", open ? "true" : "false");
    });
    list.appendChild(wrap);
  });

  /* ---------- demo model (illustrative stand-in) ---------- */
  var MARKETS = {
    IN:{label:"India", base:10500000, baseArea:1500, defArea:1500, defAge:8, coverage:"82.4%",
        rate:function(loc){ return 3800 + loc*620; }},
    US:{label:"US", base:560000, baseArea:1800, defArea:1800, defAge:15, coverage:"79.7%",
        rate:function(loc){ return 140 + loc*38; }}
  };
  var market = "IN";
  var els = {
    area:document.getElementById("area"), loc:document.getElementById("loc"), age:document.getElementById("age"),
    areaOut:document.getElementById("area-out"), locOut:document.getElementById("loc-out"), ageOut:document.getElementById("age-out"),
    estimate:document.getElementById("estimate"), interval:document.getElementById("interval-line"),
    estLabel:document.getElementById("est-label"), ood:document.getElementById("ood"),
    coverage:document.getElementById("coverage-note"),
    btnIn:document.getElementById("btn-in"), btnUs:document.getElementById("btn-us")
  };
  function fmt(v){
    if(market==="IN"){
      if(v>=1e7) return "₹"+(v/1e7).toFixed(2)+" Cr";
      return "₹"+(v/1e5).toFixed(1)+" L";
    }
    if(v>=1e6) return "$"+(v/1e6).toFixed(2)+"M";
    return "$"+Math.round(v/1000)+"k";
  }
  function ageDep(age){ return 1 - Math.min(age*0.006, 0.22); }

  function compute(){
    var m = MARKETS[market];
    var area = +els.area.value, loc = +els.loc.value, age = +els.age.value;
    var areaF = Math.pow(area/m.baseArea, 0.94);
    var locF  = m.rate(loc)/m.rate(6);
    var ageF  = ageDep(age)/ageDep(10);
    var est = m.base * areaF * locF * ageF;

    var reasons = [];
    if(area < 750) reasons.push("very small for this market");
    if(area > 3400) reasons.push("far larger than typical training homes");
    if(loc <= 2) reasons.push("location score at the edge of the training range");
    if(age >= 32) reasons.push("age beyond most training homes");

    var half = 0.075
      + Math.abs(Math.log(area/m.baseArea))*0.045
      + Math.abs(loc-6)*0.007
      + Math.max(0, age-15)*0.0016
      + reasons.length*0.02;
    half = Math.min(half, 0.26);

    return {
      area:area, loc:loc, age:age, est:est,
      low:est*(1-half), high:est*(1+half), half:half,
      reasons:reasons,
      effects:{area:(areaF-1)*100, loc:(locF-1)*100, age:(ageF-1)*100}
    };
  }

  var target = null, shown = null;
  function paintBar(id, valId, pct){
    var bar = document.getElementById(id), val = document.getElementById(valId);
    var w = Math.min(Math.abs(pct), 120)/120*50; /* % of track, centre-out */
    bar.className = "shap-bar " + (pct >= 0 ? "pos" : "neg");
    bar.style.width = w + "%";
    bar.style.left = (pct >= 0 ? 50 : 50 - w) + "%";
    val.textContent = (pct >= 0 ? "+" : "") + pct.toFixed(0) + "%";
  }
  function fillSlider(input){
    var pct = (input.value - input.min)/(input.max - input.min)*100;
    input.style.setProperty("--fill", pct + "%");
  }
  function update(){
    var r = compute();
    target = r;
    if(!shown || reduced) shown = JSON.parse(JSON.stringify(r));
    els.areaOut.textContent = r.area.toLocaleString("en-IN") + " sq ft";
    els.locOut.textContent = r.loc + " / 10";
    els.ageOut.textContent = r.age + (r.age===1 ? " yr" : " yrs");
    els.estLabel.textContent = "Illustrative estimate · " + MARKETS[market].label;
    els.estimate.textContent = fmt(r.est);
    els.interval.innerHTML = "80% interval <b>" + fmt(r.low) + " – " + fmt(r.high) + "</b> · " +
      "<span class=\"band\">±" + (r.half*100).toFixed(0) + "%</span> around the estimate";
    if(r.reasons.length){
      els.ood.textContent = "Out-of-distribution: " + r.reasons.join("; ") +
        ". The real app shows a warning for this rather than pretending precision.";
      els.ood.classList.add("show");
    } else {
      els.ood.classList.remove("show");
    }
    els.coverage.innerHTML =
      "Synthetic interval coverage — " +
      "<span class=\"" + (market==="IN" ? "active" : "") + "\">India <b>82.4%</b></span> · " +
      "<span class=\"" + (market==="US" ? "active" : "") + "\">US <b>79.7%</b></span> · target <b>80%</b><br>" +
      "5,000 synthetic rows per market. Coverage describes the synthetic data, not real listings.";
    paintBar("bar-area","val-area",r.effects.area);
    paintBar("bar-loc","val-loc",r.effects.loc);
    paintBar("bar-age","val-age",r.effects.age);
    [els.area, els.loc, els.age].forEach(fillSlider);
    draw();
  }
  [els.area, els.loc, els.age].forEach(function(s){ s.addEventListener("input", update); });

  function setMarket(next){
    market = next;
    els.btnIn.setAttribute("aria-pressed", next==="IN" ? "true" : "false");
    els.btnUs.setAttribute("aria-pressed", next==="US" ? "true" : "false");
    els.area.value = MARKETS[next].defArea;
    els.age.value = MARKETS[next].defAge;
    els.loc.value = 7;
    shown = null; /* snap: currencies don't lerp into each other */
    update();
  }
  els.btnIn.addEventListener("click", function(){ setMarket("IN"); });
  els.btnUs.addEventListener("click", function(){ setMarket("US"); });

  /* ---------- canvas skyline + interval band ---------- */
  var canvas = document.getElementById("skyline");
  var ctx = canvas.getContext("2d");
  var W = 0, H = 0;
  function resize(){
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = canvas.clientWidth; H = canvas.clientHeight;
    canvas.width = W*dpr; canvas.height = H*dpr;
    ctx.setTransform(dpr,0,0,dpr,0,0);
    draw();
  }
  /* deterministic skyline */
  var houses = [];
  (function(){
    var seed = 42;
    function rnd(){ seed = (seed*1103515245 + 12345) % 2147483648; return seed/2147483648; }
    var x = 0;
    while(x < 1.05){
      var w = 0.045 + rnd()*0.05;
      houses.push({x:x, w:w, h:0.16 + rnd()*0.34, roof:rnd() > 0.45, lit:rnd()});
      x += w + 0.006 + rnd()*0.014;
    }
  })();

  function draw(){
    if(!W || !shown) return;
    var s = shown;
    ctx.clearRect(0,0,W,H);

    /* blueprint grid */
    ctx.strokeStyle = "rgba(242,231,211,0.09)";
    ctx.lineWidth = 1;
    for(var gx=0; gx<W; gx+=44){ ctx.beginPath(); ctx.moveTo(gx,0); ctx.lineTo(gx,H); ctx.stroke(); }
    for(var gy=0; gy<H; gy+=44){ ctx.beginPath(); ctx.moveTo(0,gy); ctx.lineTo(W,gy); ctx.stroke(); }

    var ground = H - 34;
    var pad = Math.max(28, W*0.05);

    /* terracotta sun — slides with location score */
    var sunX = pad + (s.loc-1)/9 * (W - pad*2);
    var sunY = 64 + (s.age/40)*40;
    ctx.beginPath(); ctx.arc(sunX, W < 480 ? 26 : sunY, W < 480 ? 12 : 26, 0, Math.PI*2);
    ctx.fillStyle = "#c4532e"; ctx.fill();
    ctx.beginPath(); ctx.arc(sunX, W < 480 ? 26 : sunY, W < 480 ? 18 : 38, 0, Math.PI*2);
    ctx.strokeStyle = "rgba(232,163,126,0.55)"; ctx.setLineDash([4,5]); ctx.stroke(); ctx.setLineDash([]);

    /* skyline */
    houses.forEach(function(hse){
      var hx = hse.x*W, hw = hse.w*W;
      var hh = hse.h*(H*0.62) * (0.75 + s.area/4000*0.45);
      var top = ground - hh;
      ctx.fillStyle = "rgba(242,231,211,0.13)";
      ctx.strokeStyle = "rgba(242,231,211,0.65)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      if(hse.roof){
        ctx.moveTo(hx, ground); ctx.lineTo(hx, top+hh*0.16);
        ctx.lineTo(hx+hw/2, top); ctx.lineTo(hx+hw, top+hh*0.16);
        ctx.lineTo(hx+hw, ground); ctx.closePath();
      } else {
        ctx.rect(hx, top, hw, hh);
      }
      ctx.fill(); ctx.stroke();
      /* windows — more lit in better locations */
      var cols = Math.max(1, Math.floor(hw/16)), rows = Math.max(1, Math.floor(hh/26));
      for(var c=0;c<cols;c++) for(var r2=0;r2<rows;r2++){
        var on = ((c*7 + r2*13 + Math.floor(hse.lit*97)) % 10) < (2 + s.loc*0.7);
        ctx.fillStyle = on ? "rgba(240,201,121,0.9)" : "rgba(242,231,211,0.18)";
        ctx.fillRect(hx + 6 + c*((hw-10)/cols), top + hh*0.22 + r2*((hh*0.68)/rows), 5, 7);
      }
    });
    /* ground dimension line */
    ctx.strokeStyle = "rgba(242,231,211,0.8)"; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(0,ground); ctx.lineTo(W,ground); ctx.stroke();
    ctx.fillStyle = "rgba(205,191,164,0.9)";
    ctx.font = "11px 'IBM Plex Mono', monospace";
    ctx.textAlign = "left";
    ctx.fillText(market==="IN" ? "ELEVATION — INDIA" : "ELEVATION — US", pad, H-12);
    ctx.textAlign = "right";
    ctx.fillText("SCALE: ILLUSTRATIVE", W-pad, H-12);

    /* interval band on a price axis */
    var axisMin = s.est*0.52, axisMax = s.est*1.52;
    function px(v){ return pad + (v-axisMin)/(axisMax-axisMin) * (W-pad*2); }
    var bandY = Math.max(96, H*0.30), bandH = 34;
    /* axis */
    ctx.strokeStyle = "rgba(242,231,211,0.4)"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad, bandY+bandH+16); ctx.lineTo(W-pad, bandY+bandH+16); ctx.stroke();
    for(var t=0;t<=4;t++){
      var tv = axisMin + (axisMax-axisMin)*t/4, tx = px(tv);
      ctx.beginPath(); ctx.moveTo(tx, bandY+bandH+12); ctx.lineTo(tx, bandY+bandH+20); ctx.stroke();
      ctx.fillStyle = "rgba(205,191,164,0.85)"; ctx.textAlign = "center";
      ctx.fillText(fmt(tv), tx, bandY+bandH+36);
    }
    /* band */
    var x1 = px(s.low), x2 = px(s.high), xc = px(s.est);
    ctx.fillStyle = "rgba(196,83,46,0.38)";
    ctx.fillRect(x1, bandY, x2-x1, bandH);
    ctx.strokeStyle = "#e8a37e"; ctx.lineWidth = 1.6;
    ctx.strokeRect(x1, bandY, x2-x1, bandH);
    /* dashed dimension drops */
    ctx.setLineDash([4,4]); ctx.strokeStyle = "rgba(232,163,126,0.8)"; ctx.lineWidth = 1;
    [x1,x2].forEach(function(x){ ctx.beginPath(); ctx.moveTo(x,bandY-14); ctx.lineTo(x,bandY+bandH+16); ctx.stroke(); });
    ctx.setLineDash([]);
    /* estimate marker */
    ctx.strokeStyle = "#fff7ea"; ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.moveTo(xc, bandY-8); ctx.lineTo(xc, bandY+bandH+8); ctx.stroke();
    ctx.beginPath(); ctx.arc(xc, bandY+bandH/2, 6, 0, Math.PI*2);
    ctx.fillStyle = "#fff7ea"; ctx.fill();
    /* labels */
    ctx.font = "600 12.5px 'IBM Plex Mono', monospace";
    ctx.fillStyle = "#f2e7d3";
    ctx.textAlign = "center";
    if (x2-x1 < 76) ctx.textAlign = "right"; ctx.fillText(fmt(s.low), x2-x1 < 76 ? (x1+x2)/2-5 : Math.max(x1, pad+30), bandY-20);
    if (x2-x1 < 76) ctx.textAlign = "left"; ctx.fillText(fmt(s.high), x2-x1 < 76 ? (x1+x2)/2+5 : Math.min(x2, W-pad-30), bandY-20); ctx.textAlign = "center";
    ctx.font = "11px 'IBM Plex Mono', monospace";
    ctx.fillStyle = "#e8a37e";
    ctx.fillText("80% INTERVAL · ±" + (s.half*100).toFixed(0) + "%", xc, bandY-38);
  }

  /* smooth animation toward target */
  var raf = null, visible = true;
  function animate(){
    raf = null;
    if(!target || !shown) return;
    var done = true;
    ["est","low","high","half","area","loc","age"].forEach(function(k){
      var d = target[k] - shown[k];
      if(Math.abs(d) > Math.abs(target[k])*0.0015 + 0.001){ shown[k] += d*0.16; done = false; }
      else shown[k] = target[k];
    });
    draw();
    if(!done && visible && !reduced) raf = requestAnimationFrame(animate);
  }
  var baseUpdate = update;
  update = function(){ baseUpdate(); if(!reduced && visible && !raf) raf = requestAnimationFrame(animate); };
  [els.area, els.loc, els.age].forEach(function(s){ s.removeEventListener("input", baseUpdate); s.addEventListener("input", update); });

  if("IntersectionObserver" in window){
    new IntersectionObserver(function(entries){
      visible = entries[0].isIntersecting;
      if(visible) draw();
    }).observe(canvas);
  }
  window.addEventListener("resize", resize);

  /* ---------- scroll reveal ---------- */
  var revealEls = document.querySelectorAll(".reveal");
  if("IntersectionObserver" in window && !reduced){
    var io = new IntersectionObserver(function(entries){
      entries.forEach(function(e){
        if(e.isIntersecting){ e.target.classList.add("in"); io.unobserve(e.target); }
      });
    }, {threshold:0.12});
    revealEls.forEach(function(el){ io.observe(el); });
  } else {
    revealEls.forEach(function(el){ el.classList.add("in"); });
  }

  resize();
  update();
})();
