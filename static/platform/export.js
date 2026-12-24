'use strict';
// Dataset Export: choose what and which format, see what it will hold, and get the ZIP file.
(function(){
  const {$, say, call, post, send, node, row, button, number, count, when, ask} = Platform;
  const API = '/annotation/exports', SPLITS = [['train','train'], ['val','validation'], ['test','test'], ['no_split','no split']];
  const STATUS = {queued:'Waiting', running:'Creating', completed:'Ready', failed:'Failed', cancelled:'Cancelled', interrupted:'Interrupted', removed:'File deleted'};
  const plural = (total, one, many) => count(total) + ' ' + (total === 1 ? one : many);
  const images = total => plural(total, 'image', 'images');
  const PROBLEM = {annotation_left_out:'annotations were not valid and left out', outline_changed:'outlines were not valid and exported in a simpler form',
    image_missing:'image files are missing and left out', image_changed:'image files differ from the imported ones and were left out',
    image_unreadable:'image files could not be read and were left out', rotation_tag:'images have a rotation tag that other tools may apply'};
  let datasets = [], timer = null, request = 0, loadedFor = null, wasBusy = false;
  const fail = error => say(error.message, true);
  const size = bytes => bytes < 1048576 ? Math.max(1, Math.round(bytes / 1024)) + ' KB' : bytes < 1073741824 ? count(Math.round(bytes / 1048576)) + ' MB' : (bytes / 1073741824).toFixed(1) + ' GB';

  async function show(datasetId){
    datasets = (await call('/annotation/datasets/summary')).datasets.filter(item => item.images && item.status !== 'copying' && item.status !== 'importing');
    $('exportnone').hidden = !!datasets.length;
    $('exportform').hidden = !Platform.canEdit || !datasets.length;
    const before = $('exportdataset').value;
    $('exportdataset').replaceChildren(...datasets.map(item => new Option(item.name + (item.status === 'archived' ? ' (archived)' : ''), item.dataset_id)));
    const known = Platform.flow.dataset;
    const wanted = [datasetId, before, known && known.dataset_id].find(id => datasets.some(item => item.dataset_id === id));
    if(wanted) $('exportdataset').value = wanted;
    await Promise.all([list(), $('exportform').hidden ? null : versions()]);
  }
  async function versions(){
    const dataset = $('exportdataset').value, picked = loadedFor === dataset ? $('exportversion').value : '';
    const items = (await call('/annotation/coco-master/versions?dataset_id=' + encodeURIComponent(dataset))).versions.slice().reverse();
    if(dataset !== $('exportdataset').value) return;
    loadedFor = dataset;
    $('exportversion').replaceChildren(new Option('Accepted annotations now', ''), ...items.map(item => new Option('Version ' + item.version_name + ', ' + when(item.created_at), item.version_id)));
    $('exportversion').value = items.some(item => item.version_id === picked) ? picked : '';
    await preview();
  }
  const format = () => document.querySelector('[name=exportformat]:checked').value;
  function choices(){
    const options = {};
    if(format() === 'coco') options.one_file = $('exportonefile').checked;
    if(!$('exportversion').value) Object.assign(options, {complete_only:$('exportcomplete').checked, include_empty:$('exportempty').checked});
    return {dataset_id:$('exportdataset').value, version_id:$('exportversion').value || null, format:format(), options:options};
  }
  async function preview(){
    const mine = ++request;
    $('exportonefilelabel').hidden = format() !== 'coco';
    document.querySelectorAll('.exportnow').forEach(item => { item.hidden = !!$('exportversion').value; });
    $('exportstart').disabled = true;
    let data;
    try{ data = (await post(API + '/preview', choices())).preview; }
    catch(error){
      if(mine !== request) return;
      $('exportnumbers').replaceChildren(); $('exportnotes').replaceChildren(node('li', {className:'error-text'}, error.message));
      return;
    }
    if(mine !== request) return;  // A newer choice was made meanwhile.
    const splits = SPLITS.filter(([name]) => data.splits[name]).map(([name, label]) => count(data.splits[name]) + ' ' + label).join(', ');
    $('exportnumbers').replaceChildren(number('Images', count(data.images), splits), number('Annotations', count(data.annotations)),
      number('Categories', count(data.categories.length), data.categories.map(item => item.name + ' ' + count(item.annotations)).join(', ')));
    $('exportnotes').replaceChildren(...notes(data).map(([text, warning]) => node('li', {className:warning ? 'warning-text' : ''}, ...[].concat(text))));
    $('exportstart').disabled = !data.images;
  }
  // Newly uploaded photos have no split. The page of the dataset offers other shares.
  const divideButton = () => button('Divide them 70 / 20 / 10', async () => {
    try{
      await post('/annotation/datasets/' + encodeURIComponent($('exportdataset').value) + '/splits', {confirm:true, seed:42, scope:'unassigned', ratios:{train:.7, val:.2, test:.1}});
      await preview();
    }catch(error){ say(error.message, true); }
  }, '', 'link');
  function notes(data){
    const id = $('exportdataset').value, out = data.left_out, list = [], link = (path, text) => node('a', {href:'#' + path + '/' + id}, text);
    if(!data.images) list.push(['There is nothing to export with these choices.', true]);
    if(out.waiting) list.push([[images(out.waiting) + ' left out: not completely reviewed. ', link('review', 'Review them')]]);
    if(out.no_annotations) list.push([images(out.no_annotations) + ' left out: no accepted annotations.']);
    if(out.no_split) list.push([[images(out.no_split) + ' left out: not divided into training, validation, and test photos. ', divideButton()]]);
    const text = {
      partly_reviewed:total => images(total) + ' will have parts without an annotation, because those are not accepted yet. A model learns that nothing is there.',
      no_train:() => 'There are no training images. YOLO needs them for training.', no_val:() => 'There are no validation images. YOLO needs them for training.',
      outlines_become_boxes:total => plural(total, 'outline becomes a box', 'outlines become boxes') + '. Choose COCO to keep outlines.'};
    data.warnings.forEach(item => list.push([text[item.code](item.count), true]));
    return list;
  }

  async function list(){
    clearTimeout(timer);
    const items = (await call(API)).exports, busy = items.some(item => item.status === 'queued' || item.status === 'running');
    $('noexports').hidden = !!items.length; $('exporttable').hidden = !items.length;
    $('exportrows').replaceChildren(...items.map(line));
    if(wasBusy && !busy) Platform.flow.refresh();
    wasBusy = busy;
    if(busy) timer = setTimeout(() => { if(!$('view-export').hidden) list().catch(fail); }, 1000);
  }
  function line(item){
    const actions = node('span', {className:'links'}), done = item.summary, name = item.dataset + ', ' + when(item.created_at);
    if(Platform.canEdit){
      if(item.status === 'queued' || item.status === 'running') actions.append(button('Cancel', () => change(() => post(API + '/' + item.export_id + '/cancel')), 'Cancel the export of ' + name));
      if(item.available){
        const link = node('a', {href:API + '/' + item.export_id + '/download', download:item.file_name}, 'Download');
        link.setAttribute('aria-label', 'Download the export of ' + name);
        actions.append(link, button('Delete file', () => remove(item), 'Delete the file of ' + name));
      }
    }
    const status = item.status === 'running' ? 'Creating, ' + count(item.progress.done) + ' of ' + count(item.progress.total)
      : item.status === 'completed' && !item.available ? 'File not found' : STATUS[item.status];
    const problems = done ? Object.entries(done.problems) : [];
    const details = problems.length ? node('details', null, node('summary', {className:'warning-text'}, plural(problems.reduce((sum, [, total]) => sum + total, 0), 'problem', 'problems')),
      ...problems.map(([code, total]) => node('div', null, count(total) + ' ' + PROBLEM[code] + ': ' + done.problem_files.filter(entry => entry.code === code).slice(0, 20).map(entry => entry.file).join(', ')))) : '';
    return row([node('span', null, when(item.created_at), node('small', null, item.created_by)),
      node('span', null, item.dataset || '', node('small', null, item.version_id ? 'Version ' + item.title : 'Accepted annotations')), item.format.toUpperCase(),
      node('span', null, node('span', {className:'badge ' + (item.status === 'completed' && !item.available ? '' : item.status)}, status), item.error ? node('small', {className:'error-text'}, item.error) : '', details),
      [done ? count(done.images) : '', 'num'], [done ? count(done.annotations) : '', 'num'], [item.available ? size(item.size) : '', 'num'], actions]);
  }
  async function change(work){
    try{ say(''); await work(); await list(); } catch(error){ fail(error); await list().catch(() => {}); }
  }
  const remove = item => ask({title:'Delete this file?', action:'Delete file', danger:true,
    text:'The ZIP file is deleted. The dataset does not change, and you can export it again.',
    run: async () => { await send('DELETE', API + '/' + item.export_id); await list(); }});

  Platform.view('export', {needsProject:true, ofDataset:true, show:show});
  $('exportdataset').onchange = () => versions().catch(fail);
  ['exportversion','exportonefile','exportcomplete','exportempty'].forEach(id => { $(id).onchange = () => preview().catch(fail); });
  document.querySelectorAll('[name=exportformat]').forEach(item => { item.onchange = () => preview().catch(fail); });
  $('exportform').onsubmit = async event => {
    event.preventDefault();
    if($('exportstart').disabled) return;
    $('exportstart').disabled = true;
    await change(() => post(API, {...choices(), confirm:true}));
    await preview().catch(fail);
  };
})();
