'use strict';
// The numbered steps from uploaded photos to a model in use, for one dataset at a time.
(function(){
  const {$, call, node, photo, count} = Platform;
  const plural = (total, one, many) => count(total) + ' ' + (total === 1 ? one : many);
  // `views` lists the pages that belong to a step. `text` describes its state in a few words.
  const STEPS = [
    {id:'upload', views:['import'], name:'Upload dataset', path:() => 'import', text:s => s.images ? plural(s.images, 'photo', 'photos') : 'ZIP, folder, or files'},
    {id:'annotate', views:['studio'], name:'Annotate by hand', path:(id, s) => 'studio/' + id + (s && s.next_sample && s.samples < s.goal ? '/' + s.next_sample + '/' : ''),
      text:s => s.goal ? count(Math.min(s.samples, s.goal)) + ' of ' + count(s.goal) + ' samples' : 'Samples for SAM2'},
    {id:'auto', views:['auto'], name:'Auto annotate', path:id => 'auto/' + id,
      text:s => s.running ? 'SAM2 is working' : !s.ready ? 'After the samples' : s.remaining ? plural(s.remaining, 'photo', 'photos') + ' left' : 'All photos annotated'},
    {id:'review', views:['review'], name:'Review', path:id => 'review/' + id,
      text:s => s.to_review ? count(s.to_review) + ' to check' : s.corrections ? count(s.corrections) + ' to correct' : s.accepted ? plural(s.accepted, 'photo', 'photos') + ' accepted' : 'Check and accept'},
    {id:'download', views:['export'], name:'Download', path:id => 'export/' + id, text:s => s.exports ? plural(s.exports, 'file', 'files') + ' made' : 'COCO or YOLO'},
    {id:'train', views:['training','run'], name:'Train model', path:id => 'training/' + id, text:s => s.running ? 'Training' : s.trainings ? plural(s.trainings, 'training', 'trainings') : 'D-FINE, YOLO, RT-DETR'},
    {id:'use', views:['models','model','evaluation','expected'], name:'Use model', path:() => 'models', text:s => s.model || 'Test and activate'}];
  let data = null, view = 'dashboard', request = 0, later = null;

  const key = () => 'platform-dataset-' + (Platform.project ? Platform.project.projectId : '');
  const remembered = () => { try{ return localStorage.getItem(key()) || ''; }catch(error){ return ''; } };
  function choose(id){ try{ if(id) localStorage.setItem(key(), id); }catch(error){ /* Private windows may refuse. */ } }
  const state = id => (data && data.steps.find(step => step.id === id)) || {};
  const link = step => '#' + (data && data.dataset ? step.path(data.dataset.dataset_id, state(step.id)) : step.id === 'use' ? 'models' : 'import');

  async function refresh(){
    clearTimeout(later);
    const mine = ++request;
    if(!Platform.project){ data = null; $('continuephotos').replaceChildren(); return paint(); }
    try{
      const next = await call('/platform/workflow?dataset=' + encodeURIComponent(remembered()));
      if(mine !== request) return;
      data = next;
    }catch(error){ if(mine !== request) return; data = null; }
    paint();
    if(view === 'dashboard') await photos(mine);
  }
  // The dashboard shows photos of the dataset that its next step is about.
  async function photos(mine){
    let covers = [];
    try{
      const own = data && data.dataset, found = own && (await call('/annotation/datasets/summary')).datasets.find(item => item.dataset_id === own.dataset_id);
      if(found) covers = found.covers;
    }catch(error){ /* The panel also works without photos. */ }
    if(mine !== request) return;
    $('continuephotos').replaceChildren(...covers.filter((_id, place) => covers.length < 4 || place % 2 === 0).slice(0, 3).map(id => photo(id)));
  }
  // Several saves in a row ask once.
  const soon = () => { clearTimeout(later); later = setTimeout(refresh, 600); };

  function paint(){
    const now = STEPS.findIndex(step => step.views.includes(view)), empty = !data || !data.dataset;
    $('flowdataset').replaceChildren(...(data && data.datasets.length ? data.datasets.map(item => new Option(item.name, item.dataset_id)) : [new Option('No dataset yet', '')]));
    $('flowdataset').value = empty ? '' : data.dataset.dataset_id;
    $('flowdataset').disabled = empty;
    $('steps').replaceChildren(...STEPS.map((step, index) => {
      const s = state(step.id), item = node('a', {className:'step' + (s.done ? ' done' : ''), href:link(step), title:step.name},
        node('i', {ariaHidden:'true'}, s.done ? '✓' : index + 1), node('span', null, node('b', null, step.name), node('small', null, empty ? '' : step.text(s))));
      if(s.done) item.querySelector('b').append(node('span', {className:'hush'}, ' (done)'));
      if(index === now) item.setAttribute('aria-current', 'step');
      return node('li', null, item);
    }));
    const current = $('steps').children[now];  // On small screens the steps are one row that scrolls.
    if(current) $('steps').scrollLeft = current.offsetLeft - $('steps').offsetLeft - 12;
    paintBar(now, empty);
    paintStudio(empty);
    paintContinue(empty);
  }
  // Above each step: where you are, and the way to the next one.
  function paintBar(now, empty){
    const next = STEPS[now + 1];
    $('flow').hidden = now < 0 || view === 'studio' || !Platform.project;
    if($('flow').hidden) return;
    $('flowwhere').textContent = 'Step ' + (now + 1) + ' of ' + STEPS.length + (empty ? '' : ' · ' + data.dataset.name);
    $('flownext').hidden = !next || empty;
    if(next){ $('flownext').textContent = 'Next: ' + next.name; $('flownext').href = link(next); $('flownext').className = 'button' + (state(STEPS[now].id).done ? '' : ' quiet'); }
  }
  // The studio needs its height, so the way on is a button in its own bar.
  function paintStudio(empty){
    const s = state('annotate'), more = s.next_sample && s.samples < s.goal;
    $('studioflow').hidden = empty || !Platform.canEdit || !s.goal || state('auto').done;
    $('studioflow').textContent = more ? 'Next sample (' + count(s.samples) + ' of ' + count(s.goal) + ')' : 'Next: Auto annotate';
    $('studioflow').href = more ? '#studio/' + data.dataset.dataset_id + '/' + s.next_sample + '/' : link(STEPS[2]);
  }
  function paintContinue(empty){
    const step = empty ? STEPS[0] : STEPS.find(item => !state(item.id).done);
    $('continue').hidden = !Platform.project || !data;
    $('continuestep').textContent = !step ? 'All steps are done' : step.name;
    $('continuetext').textContent = !step ? 'The model of ' + data.dataset.name + ' is active. You can add photos and train again at any time.'
      : empty ? 'Upload your photos. Then the steps on this page lead you to a trained model.' : data.dataset.name + ' · ' + step.text(state(step.id));
    const finished = empty ? 0 : STEPS.filter(item => state(item.id).done).length;
    $('continuetrack').replaceChildren(...STEPS.map(item => node('i', {className:!empty && state(item.id).done ? 'done' : item === step ? 'now' : ''})),
      node('span', null, finished + ' of ' + STEPS.length + ' steps done'));
    $('continuego').textContent = !step ? 'Open models' : empty ? 'Upload dataset' : 'Continue'; $('continuego').href = step ? link(step) : '#models';
  }

  Platform.flow = {refresh, soon, choose, state, get dataset(){ return data && data.dataset; },
    // Called for each page that opens.
    async show(name, parts){
      view = name;
      document.body.classList.toggle('narrow', name === 'studio' && !!parts[0]);
      if(['studio','auto','review','export','training','dataset'].includes(name) && parts[0]) choose(parts[0]);
      paint();
      await refresh();
    }};
  $('flowdataset').onchange = () => {
    choose($('flowdataset').value);
    const step = STEPS.find(item => item.views.includes(view)), id = $('flowdataset').value;
    // Pages of one dataset change with it. Others only get new steps.
    if(['studio','auto','review','export','training'].includes(view)) Platform.go(step.id === 'annotate' ? 'studio/' + id : step.path(id));
    else if(view === 'dataset') Platform.go('dataset/' + id);
    else refresh();
  };
})();
