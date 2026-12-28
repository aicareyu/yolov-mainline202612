'use strict';
(function(){
  const {$, say, call, post, node, row, button, number, meter, when, count, percent, ask} = Platform;
  const ACTION = {dataset_created:'Dataset created', imported:'Import saved', updated:'Details changed', archived:'Dataset archived',
    restored:'Dataset restored', images_removed:'Images removed', images_restored:'Images restored', split:'Split applied',
    split_changed:'Split changed', category_added:'Category added', category_renamed:'Category renamed', category_deleted:'Category deleted',
    copy_started:'Copy started', copied:'Copy finished', copy_stopped:'Copy stopped', version_published:'Version published',
    training_job_created:'Training job created', model_registered:'Model registered', annotations_created:'Annotations drawn',
    annotations_edited:'Annotations edited', annotations_accepted:'Annotations accepted', annotations_rejected:'Annotations rejected',
    annotations_deleted:'Annotations deleted', annotations_needs_correction:'Annotations sent back',
    bulk_accepted:'Accepted from review', auto_annotated:'Annotated by SAM2', exported:'Exported'};
  const KIND = {full:'Full', settings:'Databases and settings', 'before-restore':'Saved before a restore'};
  Platform.actionName = action => ACTION[action] || Platform.words(action);
  let timer = null;

  async function show(){
    clearTimeout(timer);
    const data = await call('/platform/overview'), totals = data.totals;
    $('totals').replaceChildren(
      number('Datasets', count(totals.datasets), 'in ' + count(data.projects.length) + (data.projects.length === 1 ? ' project' : ' projects'), 'data'),
      number('Images', count(totals.images), 'in all datasets', 'image'),
      number('Annotated images', count(totals.annotated_images), percent(totals.annotated_images, totals.images) + ' of images', 'done'),
      number('Annotations to review', count(totals.pending_annotations), count(totals.correction_images) + (totals.correction_images === 1 ? ' image needs correction' : ' images need correction'), 'review'),
      number('Training jobs', count(totals.training_jobs), count(totals.active_training_jobs) + ' active', 'train'),
      number('Models', count(totals.models + totals.station_models), count(totals.station_models) + ' station weights, ' + count(totals.models) + ' registered', 'model'));
    $('noprojects').hidden = !!data.projects.length; $('projecttable').hidden = !data.projects.length;
    $('projects').replaceChildren(...data.projects.map(item => {
      const c = item.counts;
      if(!item.available) return row([item.name, 'Files not found', '', '', '']);
      const share = node('span', null, meter(c.images ? c.annotated_images / c.images : 0), percent(c.annotated_images, c.images));
      return row([item.name, [count(c.datasets), 'num'], [count(c.images), 'num'], share, [count(c.pending_annotations), 'num']]);
    }));
    $('noactivity').hidden = !!data.activity.length;
    $('activitytable').hidden = !data.activity.length;
    $('activity').replaceChildren(...data.activity.map(item =>
      row([when(item.at), Platform.actionName(item.action), [item.subject, item.detail].filter(Boolean).join(': '), item.project, item.actor])));
    $('backups').hidden = !(Platform.canEdit && Platform.project);
    if(!$('backups').hidden) await backups();
  }

  async function backups(){
    clearTimeout(timer);
    const data = await call('/projects/backups?projectId=' + encodeURIComponent(Platform.project.projectId));
    $('backupproject').textContent = Platform.project.name;
    $('backupcreate').disabled = data.running;
    $('backupcreate').textContent = data.running ? 'Creating full backup' : 'Create full backup';
    $('backuperror').hidden = !data.error; $('backuperror').textContent = data.error || '';
    $('nobackups').hidden = !!data.backups.length; $('backuptable').hidden = $('backuptable').parentNode.hidden = !data.backups.length;
    $('backuprows').replaceChildren(...data.backups.map(item => row([
      when(item.created), KIND[item.kind], [size(item.bytes), 'num'], button('Restore', () => restore(item), 'Restore the backup from ' + when(item.created))])));
    if(data.running) timer = setTimeout(() => { if(!$('view-dashboard').hidden) backups().catch(error => say(error.message, true)); }, 2000);
  }
  const size = bytes => bytes < 1048576 ? Math.max(1, Math.round(bytes / 1024)) + ' KB' : count(Math.round(bytes / 1048576)) + ' MB';

  function restore(item){
    const project = Platform.project;
    ask({title:'Restore this backup?', action:'Restore', danger:true,
      text:'Annotations and settings in ' + project.name + ' return to ' + when(item.created) + '. The current state is saved first, so you can come back to it.',
      run: async () => {
        await post('/projects/close');
        try{ await post('/projects/recover', {projectId:project.projectId, backup:item.name}); }
        finally{ await post('/projects/open', {projectId:project.projectId}); await Platform.loadProject(); }
        await show();
        say('The backup was restored.');
      }});
  }

  Platform.view('dashboard', {show:show});
  $('backupcreate').onclick = async () => {
    try{ say(''); await post('/projects/backups', {projectId:Platform.project.projectId}); await backups(); }
    catch(error){ say(error.message, true); }
  };
})();
