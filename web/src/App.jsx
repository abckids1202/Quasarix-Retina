import { useEffect, useState } from 'react';

const NAV_ITEMS = ['Overview', 'Dataset', 'Training', 'Evaluation', 'Cases'];
const LOCAL_INFERENCE_ENABLED = import.meta.env.DEV && import.meta.env.VITE_ENABLE_LOCAL_INFERENCE === 'true';
const TRAIN_COMMAND = 'python -m retina_bench.cli train --manifest data/manifests/combined.csv --config configs/default.yaml --run-dir artifacts/runs/baseline';
const AUDIT_COMMAND = 'python -m retina_bench.cli audit --manifest data/manifests/combined.csv --report artifacts/data-audit.json';
const EVALUATE_COMMAND = 'python -m retina_bench.cli evaluate --manifest data/manifests/combined.csv --checkpoint artifacts/runs/baseline/best.pt --split external --output artifacts/benchmark-idrid.json';
const PREPARE_APTOS_COMMAND = 'python -m retina_bench.cli prepare-aptos --labels data/local/aptos/train.csv --images data/local/aptos/train_images --output data/manifests/aptos.csv';
const SPLIT_COMMAND = 'python -m retina_bench.cli split --manifest data/manifests/aptos.csv --source aptos --output data/manifests/aptos-split.csv';
const PREPARE_IDRID_COMMAND = 'python -m retina_bench.cli prepare-idrid --train-labels "data/local/idrid/IDRiD_Disease Grading_Training Labels.csv" --train-images data/local/idrid/TrainingSet --test-labels "data/local/idrid/IDRiD_Disease Grading_Testing Labels.csv" --test-images data/local/idrid/TestingSet --output data/manifests/idrid-external.csv';
const MERGE_COMMAND = 'python -m retina_bench.cli merge --manifests data/manifests/aptos-split.csv data/manifests/idrid-external.csv --output data/manifests/combined.csv';

function App() {
  const [page, setPage] = useState('Overview');
  const [cases, setCases] = useState([]);
  const [benchmark, setBenchmark] = useState(null);
  const [projectStatus, setProjectStatus] = useState(null);
  const [selectedCase, setSelectedCase] = useState(null);
  const [referenceVisible, setReferenceVisible] = useState(false);
  const [showOverlay, setShowOverlay] = useState(false);
  const [overlayOpacity, setOverlayOpacity] = useState(0.5);
  const [modelInfo, setModelInfo] = useState(null);
  const [file, setFile] = useState(null);
  const [includeGradcam, setIncludeGradcam] = useState(false);
  const [prediction, setPrediction] = useState(null);
  const [requestState, setRequestState] = useState('idle');

  useEffect(() => {
    let cancelled = false;
    fetch('/cases.json')
      .then((response) => response.ok ? response.json() : [])
      .then((items) => { if (!cancelled && Array.isArray(items)) setCases(items); })
      .catch(() => {});
    if (!LOCAL_INFERENCE_ENABLED) {
      fetch('/benchmark.json')
        .then((response) => response.ok ? response.json() : null)
        .then((result) => { if (!cancelled) setBenchmark(result); })
        .catch(() => {});
      fetch('/project-status.json')
        .then((response) => response.ok ? response.json() : null)
        .then((result) => { if (!cancelled && result) setProjectStatus(result); })
        .catch(() => {});
    }
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    if (!LOCAL_INFERENCE_ENABLED) return undefined;
    let cancelled = false;
    fetch('/api/project-status')
      .then((response) => response.json())
      .then((result) => { if (!cancelled) setProjectStatus(result); })
      .catch(() => {});
    fetch('/api/benchmark')
      .then((response) => response.json())
      .then((result) => { if (!cancelled) setBenchmark(result); })
      .catch(() => {});
    fetch('/api/model-info')
      .then((response) => response.json())
      .then((result) => { if (!cancelled) setModelInfo(result); })
      .catch(() => { if (!cancelled) setModelInfo({ model_loaded: false, message: 'Local API is not connected.' }); });
    return () => { cancelled = true; };
  }, []);

  const openPage = (name) => {
    setPage(name);
    setReferenceVisible(false);
    setShowOverlay(false);
  };

  const runLocalPrediction = async (event) => {
    event.preventDefault();
    if (!file) return;
    setRequestState('loading');
    setPrediction(null);
    try {
      const form = new FormData();
      form.append('file', file);
      form.append('include_gradcam', String(includeGradcam));
      const response = await fetch('/api/research/predict', { method: 'POST', body: form });
      const result = await response.json();
      setPrediction(result);
      setRequestState('done');
    } catch {
      setPrediction({ status: 'not_scored', reason: 'Could not reach the local inference API.' });
      setRequestState('done');
    }
  };

  const chooseFile = (event) => {
    setFile(event.target.files?.[0] ?? null);
    setPrediction(null);
    setRequestState('idle');
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="wordmark" href="#overview" onClick={() => openPage('Overview')}>RetinaBench</a>
        <nav className="primary-nav" aria-label="Main navigation">
          {NAV_ITEMS.map((item) => (
            <button
              key={item}
              className={`nav-link ${page === item ? 'active' : ''}`}
              type="button"
              onClick={() => openPage(item)}
              aria-current={page === item ? 'page' : undefined}
            >
              {item}
            </button>
          ))}
        </nav>
        <div className="topbar-state">Research only</div>
      </header>

      <main>
        {page === 'Overview' && <Overview onOpen={openPage} cases={cases} benchmark={benchmark} projectStatus={projectStatus} />}
        {page === 'Dataset' && <DatasetPage />}
        {page === 'Training' && <TrainingPage />}
        {page === 'Evaluation' && <EvaluationPage benchmark={benchmark} />}
        {page === 'Cases' && (
          <CasesPage
            cases={cases}
            selectedCase={selectedCase}
            setSelectedCase={(item) => { setSelectedCase(item); setReferenceVisible(false); setShowOverlay(false); setOverlayOpacity(0.5); }}
            referenceVisible={referenceVisible}
            setReferenceVisible={setReferenceVisible}
            showOverlay={showOverlay}
            setShowOverlay={setShowOverlay}
            overlayOpacity={overlayOpacity}
            setOverlayOpacity={setOverlayOpacity}
            localEnabled={LOCAL_INFERENCE_ENABLED}
            modelInfo={modelInfo}
            file={file}
            chooseFile={chooseFile}
            includeGradcam={includeGradcam}
            setIncludeGradcam={setIncludeGradcam}
            runLocalPrediction={runLocalPrediction}
            prediction={prediction}
            requestState={requestState}
          />
        )}
      </main>

      <footer className="site-footer">
        <span>RetinaBench · research and portfolio project</span>
        <span>Not for diagnosis, screening, or treatment decisions.</span>
      </footer>
    </div>
  );
}

function PageHeading({ title, description, action }) {
  return (
    <section className="page-heading">
      <div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {action}
    </section>
  );
}

function Overview({ onOpen, cases, benchmark, projectStatus }) {
  const benchmarkReady = benchmark?.status === 'complete';
  const phaseItems = [
    ['Scope', 'Define the task, data roles, and research limits.'],
    ['Data audit', 'Check labels, image files, duplicates, and splits.'],
    ['Baseline', 'Train the first ResNet-18 model.'],
    ['Improve', 'Compare controlled changes on validation data.'],
    ['External evaluation', 'Freeze the model, then evaluate on IDRiD.'],
    ['Demo', 'Show permitted cases and documented results.'],
  ];
  return (
    <>
      <PageHeading
        title="Research workspace"
        description="A reproducible study of diabetic retinopathy grading from retinal photographs."
      />
      <div className="status-strip" aria-label="Project status">
        <StatusItem label="Dataset" value={projectStatus?.dataset_registered ? 'Manifest registered' : 'No dataset registered'} />
        <StatusItem label="Training" value={projectStatus?.baseline_trained ? 'Baseline checkpoint ready' : 'No training run yet'} />
        <StatusItem label="Evaluation" value={(benchmarkReady || projectStatus?.external_evaluation) ? 'External results available' : 'External evaluation not run'} />
        <button className="button button-primary" type="button" onClick={() => onOpen('Dataset')}>Start data audit</button>
      </div>
      <div className="overview-grid">
        <section className="phase-section" aria-labelledby="phase-title">
          <h2 id="phase-title">Project phases</h2>
          <ol className="phase-list">
            {phaseItems.map(([name, detail], index) => (
              <li key={name} className={index === 0 ? 'phase-current' : ''}>
                <span className="phase-marker" aria-hidden="true" />
                <div><h3>{name}</h3><p>{detail}</p></div>
              </li>
            ))}
          </ol>
        </section>
        <section className="case-preview" aria-labelledby="case-preview-title">
          <div className="section-heading-row">
            <h2 id="case-preview-title">Case viewer</h2>
            <button className="text-button" type="button" onClick={() => onOpen('Cases')}>Open cases</button>
          </div>
          {cases.length > 0 ? (
            <div className="case-preview-content">
              <p>{cases.length} rights-cleared case{cases.length === 1 ? '' : 's'} configured.</p>
              <button className="button button-secondary" type="button" onClick={() => onOpen('Cases')}>Explore cases</button>
            </div>
          ) : (
            <div className="empty-case">
              <div className="empty-frame" aria-hidden="true"><span>Case image</span></div>
              <div>
                <h3>Add a rights-cleared IDRiD case to preview.</h3>
                <p>After a dataset is registered, open a case from the Cases view to inspect its image and model output.</p>
                <button className="text-button" type="button" onClick={() => onOpen('Cases')}>Configure the case gallery</button>
              </div>
            </div>
          )}
        </section>
      </div>
      <section className="evaluation-preview" aria-labelledby="evaluation-preview-title">
        <div>
          <h2 id="evaluation-preview-title">Evaluation</h2>
          <p>{benchmark?.message ?? 'Results appear after the model is frozen and evaluated on IDRiD.'}</p>
        </div>
        {benchmarkReady && <button className="text-button" type="button" onClick={() => onOpen('Evaluation')}>View benchmark</button>}
      </section>
    </>
  );
}

function StatusItem({ label, value }) {
  return <div className="status-item"><span>{label}</span><strong>{value}</strong></div>;
}

function DatasetPage() {
  return (
    <>
      <PageHeading title="Dataset" description="Keep development data separate from the external evaluation set." />
      <div className="content-columns">
        <section className="content-section">
          <h2>First: register APTOS</h2>
          <p>Download the labeled training data from Kaggle yourself. The import command creates a local manifest; it does not copy images into the repository.</p>
          <CodeBlock>{PREPARE_APTOS_COMMAND}</CodeBlock>
          <h3>Then make the development split</h3>
          <p>Use patient grouping when identifiers are available. Otherwise the split is stratified by image and that limitation is recorded.</p>
          <CodeBlock>{SPLIT_COMMAND}</CodeBlock>
          <h3>Register IDRiD as external data</h3>
          <p>Use both labeled grading partitions as external evaluation data. Adjust the paths to the folders in your download.</p>
          <CodeBlock>{PREPARE_IDRID_COMMAND}</CodeBlock>
          <h3>Combine and audit both sources</h3>
          <CodeBlock>{MERGE_COMMAND}</CodeBlock>
          <CodeBlock>{AUDIT_COMMAND}</CodeBlock>
        </section>
        <aside className="side-note">
          <h2>External data</h2>
          <p>IDRiD remains untouched while you choose preprocessing, model settings, and the operating threshold.</p>
          <p>Its published grading partitions are combined as external data because RetinaBench trains only on APTOS.</p>
          <a href="https://idrid.grand-challenge.org/Data/" target="_blank" rel="noreferrer">Review IDRiD data and license</a>
        </aside>
      </div>
      <section className="content-section rule-section">
        <h2>Before you train</h2>
        <p>The combined audit checks class counts, unreadable and blank inputs, exact duplicates, dimensions, and split leakage across both sources. Do not place downloaded images or local manifests in Git.</p>
        <p className="small-note">Manifest columns and data handling are documented in <code>data/manifests/README.md</code>.</p>
      </section>
    </>
  );
}

function TrainingPage() {
  return (
    <>
      <PageHeading title="Training" description="Train one reproducible baseline before changing the architecture or preprocessing." />
      <div className="training-overview">
        <div className="training-status">
          <span className="status-rule" />
          <h2>No training run yet</h2>
          <p>After the audited train and validation splits are ready, run the baseline below. External rows are excluded by the training pipeline.</p>
        </div>
        <div className="training-facts">
          <div><span>Architecture</span><strong>ResNet-18</strong></div>
          <div><span>Input size</span><strong>224 × 224</strong></div>
          <div><span>Task</span><strong>Grades 0–1 vs. 2–4</strong></div>
          <div><span>Threshold</span><strong>Selected on validation</strong></div>
        </div>
      </div>
      <section className="content-section rule-section">
        <h2>Run the baseline</h2>
        <p>The default batch size is 4, a conservative starting point for a 4 GB GPU. The checkpoint stores the input size, threshold, configuration, and validation results.</p>
        <CodeBlock>{TRAIN_COMMAND}</CodeBlock>
        <p className="small-note">The first pretrained run may download ImageNet weights. Set <code>pretrained: false</code> in the YAML config to train without that download.</p>
      </section>
      <section className="content-section rule-section">
        <h2>Improve one factor at a time</h2>
        <p>Compare training fractions first. Then try a resolution or crop change on validation data. Keep the external evaluation sealed until the model and threshold are frozen.</p>
        <h3>Start the learning curve</h3>
        <p>Repeat the baseline with a smaller training fraction. Each run keeps the same validation split and records its majority-class baseline.</p>
        <CodeBlock>{'python -m retina_bench.cli train --manifest data/manifests/combined.csv --config configs/default.yaml --run-dir artifacts/runs/fraction-25 --train-fraction 0.25'}</CodeBlock>
        <p className="small-note">Train at 0.50 and 1.00 as well, then use <code>retina_bench.cli learning-curve</code> to plot validation sensitivity, specificity, AUROC, and AUPRC.</p>
      </section>
    </>
  );
}

function EvaluationPage({ benchmark }) {
  const ready = benchmark?.status === 'complete';
  const result = ready ? benchmark : null;
  return (
    <>
      <PageHeading title="Evaluation" description="The external benchmark is for measuring transfer, not for model selection." />
      {!result ? (
        <div className="not-run-panel">
          <span className="status-rule" />
          <h2>External evaluation not run</h2>
          <p>Freeze the checkpoint and validation threshold first. Then evaluate once on the held-out IDRiD grading set.</p>
          <CodeBlock>{EVALUATE_COMMAND}</CodeBlock>
        </div>
      ) : (
        <BenchmarkTable benchmark={result} />
      )}
      <section className="metric-guide">
        <h2>What the benchmark reports</h2>
        <dl className="metric-list">
          <div><dt>Sensitivity and specificity</dt><dd>Shown at the same frozen validation threshold.</dd></div>
          <div><dt>AUROC and AUPRC</dt><dd>Ranking performance; AUPRC depends on the positive-class prevalence.</dd></div>
          <div><dt>Confidence intervals</dt><dd>Patient-level bootstrap when IDs are present; otherwise image-level Wilson intervals with the limitation stated.</dd></div>
          <div><dt>Coverage</dt><dd>Scored and rejected input counts are visible alongside performance.</dd></div>
        </dl>
      </section>
    </>
  );
}

function BenchmarkTable({ benchmark }) {
  const pct = (value) => value == null ? '—' : `${(value * 100).toFixed(1)}%`;
  const interval = (value) => value ? `${pct(value[0])}–${pct(value[1])}` : '—';
  const rows = [
    ['External images', benchmark.n_images_total ?? benchmark.n_images ?? '—'],
    ['Scored images', benchmark.n_scored ?? benchmark.scored ?? '—'],
    ['Scored grade 2–4', benchmark.n_positive ?? '—'],
    ['Scored grade 0–1', benchmark.n_negative ?? '—'],
    ['Threshold', benchmark.threshold?.toFixed?.(3) ?? '—'],
    ['Sensitivity', pct(benchmark.sensitivity)],
    ['Sensitivity interval', interval(benchmark.sensitivity_interval)],
    ['Specificity', pct(benchmark.specificity)],
    ['Specificity interval', interval(benchmark.specificity_interval)],
    ['Precision', pct(benchmark.precision)],
    ['AUROC', benchmark.auroc?.toFixed?.(3) ?? '—'],
    ['AUPRC', benchmark.auprc?.toFixed?.(3) ?? '—'],
    ['Scored / rejected', `${benchmark.scored ?? 0} / ${benchmark.rejected ?? 0}`],
    ['Rejected grade 2–4', benchmark.rejected_positive ?? 0],
    ['Coverage', pct(benchmark.coverage)],
  ];
  return (
    <section className="benchmark-result">
      <div className="section-heading-row"><div><h2>IDRiD external results</h2><p>{benchmark.model_version} · {benchmark.confidence_interval_unit}-level uncertainty</p></div><span className="result-rule">Frozen threshold</span></div>
      <dl className="benchmark-grid">{rows.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl>
      <p className="small-note">Research benchmark only. Interpret alongside the dataset size, confidence intervals, and error review.</p>
    </section>
  );
}

function CasesPage(props) {
  const {
    cases, selectedCase, setSelectedCase, referenceVisible, setReferenceVisible,
    showOverlay, setShowOverlay, overlayOpacity, setOverlayOpacity, localEnabled, modelInfo, file, chooseFile,
    includeGradcam, setIncludeGradcam, runLocalPrediction, prediction, requestState,
  } = props;
  return (
    <>
      <PageHeading title="Cases" description="Inspect permitted examples, model output, and failure cases without implying a clinical result." />
      {cases.length > 0 ? (
        <div className="case-workspace">
          <aside className="case-list">
            <h2>Available cases</h2>
            {cases.map((item) => (
              <button key={item.id} className={`case-row ${selectedCase?.id === item.id ? 'selected' : ''}`} type="button" onClick={() => setSelectedCase(item)}>
                <span>{item.id}</span><small>{item.source} · {item.model_version}</small>
              </button>
            ))}
          </aside>
          <CaseDetail item={selectedCase ?? cases[0]} referenceVisible={referenceVisible} setReferenceVisible={setReferenceVisible} showOverlay={showOverlay} setShowOverlay={setShowOverlay} overlayOpacity={overlayOpacity} setOverlayOpacity={setOverlayOpacity} />
        </div>
      ) : (
        <div className="not-run-panel case-empty-panel">
          <div className="case-empty-mark" aria-hidden="true"><span /></div>
          <h2>No rights-cleared cases configured</h2>
          <p>Add a case to <code>web/public/cases.json</code> only after confirming that the image and any derived overlay can be displayed. Include its source, license, attribution, model version, score, and reference grade.</p>
          <a className="inline-link" href="https://idrid.grand-challenge.org/Data/" target="_blank" rel="noreferrer">Review IDRiD attribution requirements</a>
        </div>
      )}
      {localEnabled && <LocalInference modelInfo={modelInfo} file={file} chooseFile={chooseFile} includeGradcam={includeGradcam} setIncludeGradcam={setIncludeGradcam} runLocalPrediction={runLocalPrediction} prediction={prediction} requestState={requestState} />}
    </>
  );
}

function CaseDetail({ item, referenceVisible, setReferenceVisible, showOverlay, setShowOverlay, overlayOpacity, setOverlayOpacity }) {
  return (
    <section className="case-detail">
      <div className="section-heading-row"><div><h2>{item.title ?? item.id}</h2><p>{item.source} · {item.model_version}</p></div></div>
      <div className="case-images">
        <figure className="case-figure">
          <div className="case-image-area"><img src={item.image} alt="Rights-cleared retinal case, original image" /></div>
          <figcaption>Original image · <a href={item.image} target="_blank" rel="noreferrer">Open full size</a></figcaption>
        </figure>
        {item.overlay && (
          <figure className="case-figure">
            <div className="case-image-area overlay-frame">
              <img src={item.image} alt="Original retinal case" />
              {showOverlay && <img className="overlay-layer" src={item.overlay} alt="Regions influencing the model score" style={{ opacity: overlayOpacity }} />}
            </div>
            <figcaption>Regions influencing the model score · coarse attribution, not lesion segmentation</figcaption>
            <div className="overlay-controls">
              <button className="text-button" type="button" onClick={() => setShowOverlay(!showOverlay)}>{showOverlay ? 'Turn overlay off' : 'Turn overlay on'}</button>
              <label>Overlay opacity <input type="range" min="0" max="1" step="0.05" value={overlayOpacity} onChange={(event) => setOverlayOpacity(Number(event.target.value))} disabled={!showOverlay} /></label>
              <a href={item.overlay} target="_blank" rel="noreferrer">Open overlay full size</a>
            </div>
          </figure>
        )}
      </div>
      <div className="case-result-grid">
        <div><span>Research model score</span><strong>{typeof item.score === 'number' ? item.score.toFixed(3) : '—'}</strong></div>
        <div><span>Predicted grade group</span><strong>{item.predicted_label ?? '—'}</strong></div>
        <div><span>Threshold</span><strong>{typeof item.threshold === 'number' ? item.threshold.toFixed(3) : '—'}</strong></div>
        <div><span>Model version</span><strong>{item.model_version ?? '—'}</strong></div>
      </div>
      <button className="button button-secondary" type="button" onClick={() => setReferenceVisible(!referenceVisible)}>{referenceVisible ? 'Hide reference' : 'Reveal reference'}</button>
      {referenceVisible && <p className="reference-result">Reference grade: {item.reference_grade ?? 'Not provided'}</p>}
      <p className="case-attribution">{item.attribution} {item.license ? `· ${item.license}` : ''}</p>
    </section>
  );
}

function LocalInference({ modelInfo, file, chooseFile, includeGradcam, setIncludeGradcam, runLocalPrediction, prediction, requestState }) {
  return (
    <section className="local-inference">
      <div className="section-heading-row"><div><h2>Local inference</h2><p>Files are processed in memory by the local API and are not saved.</p></div><span className={modelInfo?.model_loaded ? 'api-state connected' : 'api-state'}>{modelInfo?.model_loaded ? 'Model loaded' : 'Model unavailable'}</span></div>
      <p className="small-note">Use only a sample image you are authorized to process. Input checks do not verify that an image is a fundus photograph or assess clinical quality.</p>
      <form onSubmit={runLocalPrediction}>
        <label className="file-control">Choose permitted image<input type="file" accept="image/*" onChange={chooseFile} /></label>
        {file && <span className="selected-file">{file.name}</span>}
        <label className="checkbox-control"><input type="checkbox" checked={includeGradcam} onChange={(event) => setIncludeGradcam(event.target.checked)} /> Include Grad-CAM attribution overlay</label>
        <button className="button button-primary" type="submit" disabled={!file || requestState === 'loading'}>{requestState === 'loading' ? 'Scoring…' : 'Run local prediction'}</button>
      </form>
      {prediction && <PredictionResult prediction={prediction} />}
      {!modelInfo?.model_loaded && <p className="small-note">{modelInfo?.message ?? 'Start the API with a trained checkpoint to enable inference.'}</p>}
    </section>
  );
}

function PredictionResult({ prediction }) {
  if (prediction.status !== 'scored') return <div className="prediction-message"><strong>Not scored</strong><span>{prediction.reason}</span></div>;
  return (
    <div className="prediction-result">
      <div className="prediction-score"><span>Research model score</span><strong>{prediction.score.toFixed(3)}</strong></div>
      <dl><div><dt>Predicted grade group</dt><dd>{prediction.predicted_label}</dd></div><div><dt>Threshold</dt><dd>{prediction.threshold.toFixed(3)}</dd></div><div><dt>Model version</dt><dd>{prediction.model_version}</dd></div></dl>
      {prediction.overlay_data_url && <figure><img src={prediction.overlay_data_url} alt={prediction.overlay_label} /><figcaption>{prediction.overlay_label}. This coarse attribution map is not lesion segmentation or proof that a prediction is correct.</figcaption></figure>}
      <p className="small-note">This score is for research demonstration only. It is not a diagnosis or calibrated probability.</p>
    </div>
  );
}

function CodeBlock({ children }) {
  return <pre className="code-block"><code>{children}</code></pre>;
}

export default App;
