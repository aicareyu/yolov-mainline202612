'use strict';
(function(){
  const {$, say, call, post, row, words, when, count, number} = Platform;
  const API = '/annotation/imports';
  const BATCH_FILES = 50, BATCH_BYTES = 64 * 1024 * 1024;
  const STATUS = {uploading:'Upload not finished', scanning:'Checking', ready:'Ready to save', importing:'Saving',
    completed:'Saved', failed:'Failed', cancelled:'Discarded', interrupted:'Interrupted'};
  const FORMAT = {coco:'COCO', yolo:'YOLO', images:'Images only'};
  const SPLIT = {train:'train', valid:'validation', test:'test', capture:'no split'};
  const SEVERITY = {error:'Error', warning:'Warning', info:'Note'};
  let job = null, timer = null, formFor = null, issueOffset = 0, uploading = false, canEdit = false, datasets = [];

  // Upload ------------------------------------------------------------------
  function send(method, url, body, onProgress){
    return new Promise((resolve, reject) => {
      const request = new XMLHttpRequest();
      request.open(method, url);
      request.upload.onprogress = event => onProgress(event.loaded);
      request.onload = () => {
        let data = null;
        try{ data = JSON.parse(request.responseText); }catch(error){ /* handled below */ }
        if(data && data.success) resolve(data);
        else reject(new Error((data && data.error) || 'The upload failed (' + request.status + ').'));
      };
      request.onerror = () => reject(new Error('The upload was cut off. Check that the application is running.'));
      request.send(body);
    });
  }
  function showUpload(name, sent, total){
    $('job').hidden = false; $('upload').hidden = true;
    ['summary','confirm','save','resume','cancel','another','annotate','joberror'].forEach(id => { $(id).hidden = true; });
    $('jobname').textContent = name;
    $('jobstatus').textContent = 'Uploading'; $('jobstatus').className = 'badge';
    $('running').hidden = false;
    $('phase').textContent = 'Uploading ' + Math.floor(sent / 1048576) + ' of ' + Math.ceil(total / 1048576) + ' MB';
    $('progress').value = total ? sent / total : 0;
  }
  async function upload(kind, files){
    if(uploading || !files.length) return;
    const pathOf = file => file.webkitRelativePath || file.name;
    const name = kind === 'zip' ? files[0].name : (files[0].webkitRelativePath ? files[0].webkitRelativePath.split('/')[0] : files.length + ' files');
    const total = files.reduce((sum, file) => sum + file.size, 0);
    uploading = true; say('');
    let created = null;
    try{
      showUpload(name, 0, total);
      created = (await post(API, {name:name, source_type:kind})).import;
      const url = API + '/' + created.import_id;
      if(kind === 'zip'){
        await send('PUT', url + '/archive', files[0], sent => showUpload(name, sent, total));
      }else{
        let sent = 0;
        for(let start = 0; start < files.length;){
          let end = start, size = 0;
          while(end < files.length && end - start < BATCH_FILES && (end === start || size + files[end].size <= BATCH_BYTES)) size += files[end++].size;
          const batch = files.slice(start, end), form = new FormData();
          form.append('paths', JSON.stringify(batch.map(pathOf)));
          batch.forEach(file => form.append('files', file, file.name));
          await send('POST', url + '/files', form, part => showUpload(name, sent + Math.min(part, size), total));
          sent += size; start = end;
        }
      }
      uploading = false;
      show((await post(url + '/scan')).import);
    }catch(error){
      uploading = false;
      if(created) await post(API + '/' + created.import_id + '/cancel').catch(() => {});
      reset(); say(error.message, true);
    }
    lists();
  }

  // Current import ----------------------------------------------------------
  function reset(){
    clearTimeout(timer); job = null; formFor = null;
    $('job').hidden = true; $('upload').hidden = !canEdit;
    ['zip','folder','files'].forEach(id => { $(id).value = ''; });
  }
  function show(next){
    clearTimeout(timer);
    const fresh = !job || job.import_id !== next.import_id;
    const settled = job && !fresh && job.status !== next.status;
    job = next;
    if(fresh || settled){ issueOffset = 0; $('issuerows').textContent = ''; $('issuelist').hidden = true; $('moreissues').hidden = true; }
    const busy = job.status === 'scanning' || job.status === 'importing';
    $('upload').hidden = true; $('job').hidden = false;
    $('jobname').textContent = job.name;
    $('jobstatus').textContent = STATUS[job.status] || job.status;
    $('jobstatus').className = 'badge ' + job.status;
    $('running').hidden = !busy;
    if(busy){
      const {done, total} = job.progress;
      $('phase').textContent = (job.status === 'scanning' ? 'Checking files' : 'Saving images and annotations') + (total ? ': ' + count(done) + ' of ' + count(total) : '');
      if(total) $('progress').value = done / total; else $('progress').removeAttribute('value');
      timer = setTimeout(poll, 700);
    }
    $('joberror').hidden = !job.error; $('joberror').textContent = job.error || '';
    paintSummary();
    const ready = job.status === 'ready' && canEdit;
    $('confirm').hidden = !(ready && job.summary.can_import);
    if(!$('confirm').hidden && formFor !== job.import_id) fillForm();
    $('save').hidden = $('confirm').hidden;
    $('resume').hidden = !(canEdit && job.status === 'interrupted');
    $('cancel').hidden = !(canEdit && job.stage !== 'commit' && job.status !== 'cancelled');
    $('annotate').hidden = job.status !== 'completed'; $('annotate').href = '#studio/' + (job.dataset_id || '');
    $('another').hidden = busy;
    if(ready && !job.summary.can_import){ $('joberror').hidden = false; $('joberror').textContent = 'No usable images were found, so there is nothing to save.'; }
    if(settled) lists();
    if(settled && job.status === 'completed'){ Platform.flow.choose(job.dataset_id); Platform.flow.refresh(); }
  }
  async function poll(){
    const id = job && job.import_id;
    try{
      const next = (await call(API + '/' + id)).import;
      if(job && job.import_id === id) show(next);
    }catch(error){
      say(error.message, true);
      if(job && job.import_id === id) timer = setTimeout(poll, 4000);
    }
  }
  function paintSummary(){
    const summary = job.summary;
    $('summary').hidden = !summary && !job.issue_codes.length;
    $('numbers').textContent = '';
    if(summary){
      const splits = Object.entries(summary.splits).map(([name, total]) => count(total) + ' ' + (SPLIT[name] || name)).join(', ');
      $('numbers').append(
        number('Format', FORMAT[summary.format]),
        number('Images to import', count(summary.images.importable), count(summary.images.skipped) + ' skipped'),
        number('Annotations to import', count(summary.annotations.importable), count(summary.annotations.skipped) + ' skipped'),
        number('Images without annotations', count(summary.images.unannotated)),
        number('Splits', Object.keys(summary.splits).length, splits));
      if(job.saved && job.status === 'completed') $('numbers').append(number('Saved', count(job.saved.images) + ' images', count(job.saved.annotations) + ' annotations'));
    }
    $('issues').hidden = !job.issue_codes.length;
    $('report').href = API + '/' + job.import_id + '/issues.csv';
    const order = {error:0, warning:1, info:2};
    $('issuecodes').replaceChildren(...job.issue_codes.slice().sort((a, b) => order[a.severity] - order[b.severity]).map(item =>
      row([[SEVERITY[item.severity], item.severity + '-text'], words(item.code), [count(item.count), 'num'], [count(item.affected_annotations), 'num']])));
  }
  async function issues(){
    try{
      const data = await call(API + '/' + job.import_id + '/issues?limit=100&offset=' + issueOffset);
      data.issues.forEach(item => $('issuerows').append(row([item.file, item.detail])));
      issueOffset += data.issues.length;
      $('issuelist').hidden = false; $('moreissues').hidden = issueOffset >= data.total;
    }catch(error){ say(error.message, true); }
  }
  function fillForm(){
    formFor = job.import_id;
    $('target').replaceChildren(new Option('Create a new dataset', ''), ...datasets.map(item => new Option('Add to ' + item.name, item.dataset_id)));
    $('name').value = job.name.replace(/\.zip$/i, '').replace(/[\\/]|\.\./g, ' ').slice(0, 80);
    $('description').value = ''; $('view').value = 'GENERAL';
    const found = job.summary.categories;
    $('categories').hidden = !found.length; $('newcategories').hidden = !!found.length;
    $('categorynames').value = 'PRESENT, ABSENT';
    if(datasets.some(item => item.dataset_id === preferred)) $('target').value = preferred;
    $('categoryrows').replaceChildren(...found.map(item => {
      const box = document.createElement('input'), name = document.createElement('input');
      box.type = 'checkbox'; box.checked = !item.suggest_skip; box.dataset.category = item.category;
      box.setAttribute('aria-label', 'Import ' + item.name);
      name.value = item.name; name.maxLength = 80; name.setAttribute('aria-label', 'Name for ' + item.name);
      const line = row([box, name, item.source_id, [count(item.annotations), 'num']]);
      if(item.suggest_skip) line.children[1].append(' Unused parent category');
      return line;
    }));
    targetChanged();
  }
  function targetChanged(){
    document.querySelectorAll('.new').forEach(item => { item.hidden = !!$('target').value; });
    if(job && !job.summary.categories.length) $('newcategories').hidden = !!$('target').value;
  }
  async function act(name, body){
    ['save','resume','cancel'].forEach(id => { $(id).disabled = true; });
    try{ say(''); show((await post(API + '/' + job.import_id + '/' + name, body)).import); return true; }
    catch(error){ say(error.message, true); return false; }
    finally{ ['save','resume','cancel'].forEach(id => { $(id).disabled = false; }); }
  }
  function save(){
    const body = {confirm:true}, target = $('target').value;
    if(target) body.dataset_id = target;
    else Object.assign(body, {name:$('name').value, view:$('view').value, description:$('description').value});
    body.categories = job.summary.categories.length
      ? [...$('categoryrows').children].map(line => {
          const [box, name] = line.querySelectorAll('input');
          return {category:Number(box.dataset.category), include:box.checked, name:name.value};
        })
      : target ? [] : $('categorynames').value.split(',').map(text => text.trim()).filter(Boolean);
    act('confirm', body);
  }

  // Lists -------------------------------------------------------------------
  async function lists(){
    try{
      const [sets, imports] = await Promise.all([call('/annotation/datasets'), call(API)]);
      datasets = sets.datasets;
      $('noimports').hidden = !!imports.imports.length; $('importtable').hidden = !imports.imports.length;
      $('imports').replaceChildren(...imports.imports.map(item => {
        const open = document.createElement('button');
        open.type = 'button'; open.className = 'link'; open.textContent = 'Open'; open.setAttribute('aria-label', 'Open ' + item.name);
        open.onclick = () => { if(uploading) return; say(''); formFor = null; show(item); $('job').scrollIntoView({block:'start'}); };
        return row([item.name, STATUS[item.status] || item.status, when(item.created_at), item.created_by, open]);
      }));
      return imports.imports;
    }catch(error){ say(error.message, true); return []; }
  }

  let project = null, preferred = '';
  Platform.view('import', {
    needsProject: true,
    busy: () => uploading,
    async show(dataset){
      canEdit = Platform.canEdit;
      preferred = dataset || '';
      if(project !== Platform.project.projectId){
        project = Platform.project.projectId;
        reset();
        const active = (await lists()).find(item => item.status === 'scanning' || item.status === 'importing');
        if(active) show(active);
      }else await lists();
      const target = datasets.find(item => item.dataset_id === preferred);
      $('importtarget').hidden = !target;
      $('importtarget').textContent = target ? 'Images will be added to ' + target.name + '. You can change this before saving.' : '';
      if(target && $('target').options.length){ $('target').value = preferred; targetChanged(); }
    }
  });
  $('zip').onchange = event => upload('zip', [...event.target.files]);
  $('folder').onchange = event => upload('files', [...event.target.files]);
  $('files').onchange = event => {
    const chosen = [...event.target.files];
    upload(chosen.length === 1 && /\.zip$/i.test(chosen[0].name) ? 'zip' : 'files', chosen);
  };
  ['dragover','dragleave','drop'].forEach(kind => $('zipdrop').addEventListener(kind, event => {
    event.preventDefault();
    $('zipdrop').classList.toggle('over', kind === 'dragover');
    if(kind !== 'drop') return;
    const files = [...event.dataTransfer.files];
    if(files.length === 1 && /\.zip$/i.test(files[0].name)) upload('zip', files);
    else say('Drop one .zip file here. Use Folder or Files for anything else.', true);
  }));
  $('confirm').onsubmit = event => { event.preventDefault(); save(); };
  $('target').onchange = targetChanged;
  $('save').onclick = save;
  $('resume').onclick = () => act('resume');
  $('cancel').onclick = async () => { if(await act('cancel')){ reset(); lists(); say('The upload was discarded. No dataset was changed.'); } };
  $('another').onclick = () => { say(''); reset(); lists(); };
  $('showissues').onclick = () => { if(!issueOffset) issues(); else $('issuelist').hidden = !$('issuelist').hidden; };
  $('moreissues').onclick = issues;
  window.addEventListener('beforeunload', event => { if(uploading) event.preventDefault(); });
})();
