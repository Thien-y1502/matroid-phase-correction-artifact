function manifest = generate_figures_matlab(inputRoot, outputDir)
%GENERATE_FIGURES_MATLAB Regenerate four empirical figures from frozen CSVs.
% Delivery status: SOURCE PROVIDED, NOT EXECUTED IN THE DELIVERY ENVIRONMENT.
% Neither MATLAB nor Octave was available there. Existing manuscript figures
% were generated and visually verified with Matplotlib, not with this file.
%
% Usage (from this folder):
%   manifest = generate_figures_matlab;
%   manifest = generate_figures_matlab('/path/to/paper-package');
%   manifest = generate_figures_matlab('/path/to/final-run', '/path/to/output');
%
% Designed for MATLAB R2020b or later with the standard JVM. No Statistics
% Toolbox is required. This reads final evidence; it runs no quantum circuit.
% It writes PDF, SVG, 450-dpi PNG, plot CSVs, captions, and provenance JSON.
% Native MATLAB execution and visual inspection remain required before a
% MATLAB-rendered replacement is promoted into the manuscript.

paperRoot = fileparts(fileparts(mfilename('fullpath')));
if nargin < 1 || isempty(inputRoot), inputRoot = paperRoot; end
if nargin < 2 || isempty(outputDir), outputDir = fullfile(paperRoot, 'matlab_output'); end
inputRoot = char(inputRoot); outputDir = char(outputDir);
assert(~verLessThan('matlab', '9.9'), 'MATLAB R2020b or later is required.');
assert(usejava('jvm'), 'The standard JVM is required for SHA-256 provenance.');
if isfolder(fullfile(inputRoot, 'processed_results'))
    dataDir = fullfile(inputRoot, 'processed_results');
elseif isfolder(fullfile(inputRoot, 'data'))
    dataDir = fullfile(inputRoot, 'data');
else
    dataDir = inputRoot;
end
if ~isfolder(outputDir), mkdir(outputDir); end

names = {'scores','resources','precision','shots','arithmetic_resources'};
expected = {
    'f3d3adbf980948d8784bac32ea1bdaebd87e1af2ae8cd21be6b61bf6c46a683e', ...
    'e6ae14d93f8fe59bd1040d8ffc3eec54518e62f2768d0d20e1b0437d0576d1df', ...
    '9f8c1a6292a3e21179fcf569710a6b3408e919c994321ca6cd7f68982e880f3f', ...
    'b68c59a7c10f8a90a4c9a8d5d17d35f8700682c6f362728d7b69d4baec403399', ...
    'dcef408512e32f5c8518d10e6b619afed09affa7bd29c571d737a5deb49bf56b'};
data = struct; provenance = struct;
for k = 1:numel(names)
    path = fullfile(dataDir, [names{k} '.csv']);
    assert(isfile(path), 'Missing frozen input: %s', path);
    observed = sha256_file(path);
    assert(strcmp(observed, expected{k}), 'Frozen input hash mismatch: %s', path);
    data.(names{k}) = readtable(path, 'TextType','string', 'VariableNamingRule','preserve');
    provenance.(names{k}) = struct('path',path,'sha256',observed);
end
S = data.scores; R = data.resources; P = data.precision;
W = data.shots; A = data.arithmetic_resources;
methods = ["Slater_plus_mod3", "conditional_DPP_compiled", "signed_Slater"];
allMethods = [methods, "conditional_DPP_integer_arithmetic"];
labels = {'Slater + mod-3', 'Conditional DPP (compiled)', 'Signed Slater', 'DPP arithmetic (finite)'};
colors = [0 .4471 .6980; 0 .6196 .4510; .8353 .3686 0; .5451 .3922 .6510];
markers = {'o','s','d','^'};
caseOrder = ["rank1_opposite__uniform"; "rank1_opposite__weighted"; ...
    "rank1_triplet__uniform"; "triangle__uniform"; "triangle__weighted"; ...
    "rank2_parallel4__uniform"; "rank2_parallel4__weighted"; "cycle4__uniform"; ...
    "diamond__uniform"; "k4__uniform"; "k4__weighted"; "dual_diamond__uniform"; ...
    "dual_diamond__weighted"; "dual_k4__uniform"; "dual_k4__weighted"; ...
    "cycle5__uniform"; "fan5__uniform"; "fan5__weighted"; "k5__uniform"; ...
    "k5__weighted"; "loop_coloop__uniform"; "direct_sum__uniform"; ...
    "k4_permuted__uniform"; "k4_reoriented__uniform"];
bits = [6 8 10 12 16]; floorValue = 1e-15;

assert(height(S)==72 && height(R)==108 && height(P)==240 && height(W)==33 && height(A)==3);
assert(isequal(sort(unique(S.instance_id)), sort(caseOrder)));
assert(isequal(sort(unique(S.method)), sort(methods(:))));
assert(all(isfinite(S.fidelity)) && all(S.fidelity>=0 & S.fidelity<=1));
assert(all(W.shots==8192) && all(W.zero_count==round(W.zero_count)));
assert(all(abs(W.zero_frequency-W.zero_count./W.shots)<1e-14));
assert(numel(unique(W.instance_id))==11);
assert(all(W.ci_low<=W.zero_frequency & W.zero_frequency<=W.ci_high));
assert(all(ismember(P.angle_bits,bits)) && all(P.fidelity>=0 & P.fidelity<=1));
for c = 1:numel(caseOrder)
    for k = 1:3
        assert(sum(S.instance_id==caseOrder(c) & S.method==methods(k))==1);
    end
    for k = 1:2
        block = P(P.instance_id==caseOrder(c) & P.method==methods(k),:);
        assert(isequal(sort(block.angle_bits(:)).',bits));
    end
end
assert(sum(R.topology=="all_to_all")==72 && sum(R.topology=="line")==36);
verifierFlag=lower(string(R.measurement_or_verifier_included));
assert(all(R.optimization_level==1) && all(ismember(verifierFlag,["false","0"])));
assert(all(A.method==allMethods(4)) && all(A.topology=="all_to_all"));
assert(all(ismember(A.instance_id,["rank1_opposite__uniform","triangle__uniform","rank2_parallel4__uniform"])));

manifest = struct('status','RUNNING', 'generator','MATLAB', 'matlab_version',version, ...
    'source_run','9de910bb40cb487b', 'source_scientific_hash', ...
    '9de910bb40cb487b8134de93262c68c9b1e7164b60a06d1f4b4b43d4b1d53909', ...
    'delivery_source_status','Provided unexecuted; execution status in this manifest describes the current invocation only', ...
    'source_sha256',sha256_file([mfilename('fullpath') '.m']), ...
    'inputs',provenance, 'visual_qa','NOT_PERFORMED', 'figures',{{}});
write_json(fullfile(outputDir,'matlab_figure_manifest.json'),manifest);

try
    % Figure 1: every ideal fidelity, with categorical vertical offsets only.
    f = new_figure(180,122); offsets = [-.17 0 .17];
    regimes = ["uniform","weighted"];
    panelPositions = [.18 .18 .295 .66; .69 .18 .295 .66];
    for panel = 1:2
        ax = axes(f,'Position',panelPositions(panel,:)); axis_style(ax); hold(ax,'on');
        cases = caseOrder(endsWith(caseOrder,"__"+regimes(panel)));
        for j = 1:numel(cases), yline(ax,j,'Color',[.93 .93 .93],'LineWidth',.4); end
        for k = 1:3
            values = zeros(numel(cases),1);
            for j = 1:numel(cases)
                values(j)=S.fidelity(S.instance_id==cases(j) & S.method==methods(k));
            end
            plot(ax,values,(1:numel(cases)).'+offsets(k),markers{k}, ...
                'Color',colors(k,:),'MarkerFaceColor',colors(k,:),'MarkerEdgeColor','w', ...
                'MarkerSize',4.6,'LineWidth',.4);
        end
        rowLabels = cell(numel(cases),1);
        for j=1:numel(cases)
            m = S.m(S.instance_id==cases(j) & S.method==methods(1));
            rowLabels{j}=sprintf('%s (%d)',case_label(cases(j),false),m);
        end
        set(ax,'YTick',1:numel(cases),'YTickLabel',rowLabels,'YDir','reverse', ...
            'YLim',[.45 numel(cases)+.6],'XLim',[-.035 1.04],'XTick',0:.25:1);
        xlabel(ax,'Coherent fidelity');
        if panel==1, t='(a) Uniform weights'; else, t='(b) Nonuniform weights'; end
        title(ax,sprintf('%s; n=%d',t,numel(cases)),'FontWeight','normal','FontSize',8.4);
    end
    figure_legend(f,1:3,labels,colors,markers,[.10 .91 .88 .05]);
    footer(f,'Parentheses give data qubits m. Vertical offsets separate methods.',.04);
    caption = ['Ideal coherent fidelity for all 24 fixed cases (16 uniform, eight weighted). ' ...
        'Each point uses an independent determinant target. Vertical offsets separate methods without changing fidelity. ' ...
        'Signed Slater is a negative control. Conditional DPP uses exponential prefix compilation. ' ...
        'Deterministic state comparisons have no sampling confidence intervals.'];
    manifest.figures{end+1}=save_figure(f,outputDir,'matlab_fig01_coherent_fidelity_180mm',S,caption,provenance);

    % Figure 2: preparation-only CX and two-qubit depth, all saved seeds.
    fields={'instance_id','method','topology','compiler_seed','total_qubits','compiled_cx', ...
        'compiled_depth','two_qubit_depth','preprocessing_seconds'};
    plotR=[R(ismember(R.method,methods(1:2)),fields);A(:,fields)];
    plotR.m=zeros(height(plotR),1);
    for j=1:height(plotR)
        plotR.m(j)=S.m(S.instance_id==plotR.instance_id(j) & S.method==methods(1));
    end
    assert(height(plotR)==75 && all(plotR.compiled_cx>0) && all(plotR.two_qubit_depth>0));
    f=new_figure(180,138); metricNames={'compiled_cx','two_qubit_depth'};
    axisNames={'CX gates (log scale)','Two-qubit depth (log scale)'};
    topologies=["all_to_all","line"]; topologyLabels={'All-to-all','Linear connectivity'};
    for rr=1:2
        for cc=1:2
            x=.115+(cc-1)*.465; y=.565-(rr-1)*.38;
            ax=axes(f,'Position',[x y .405 .255]); axis_style(ax); hold(ax,'on');
            block=plotR(plotR.topology==topologies(cc),:);
            for k=[1 2 4]
                pts=block(block.method==allMethods(k),:);
                plot(ax,pts.m,pts.(metricNames{rr}),markers{k},'Color',colors(k,:), ...
                    'MarkerFaceColor',colors(k,:),'MarkerEdgeColor','w','MarkerSize',4.6,'LineWidth',.4);
            end
            set(ax,'YScale','log','TickLabelInterpreter','tex','XLim',[min(block.m)-.45 max(block.m)+.45], ...
                'XTick',unique(block.m),'YGrid','on');
            lo=max(.8,min(block.(metricNames{rr}))*.7); hi=max(block.(metricNames{rr}))*1.65;
            ylim(ax,[lo hi]); xlabel(ax,'Data qubits m'); ylabel(ax,axisNames{rr});
            title(ax,sprintf('(%c) %s','a'+(rr-1)*2+cc-1,topologyLabels{cc}), ...
                'FontWeight','normal','FontSize',8.4);
        end
    end
    figure_legend(f,[1 2 4],labels,colors,markers,[.04 .915 .94 .05]);
    footer(f,'All 75 compiled records retained, including coincident points; preparation only.',.073);
    footer(f,'Prefix compilation is exponential; arithmetic points are finite microcases.',.039);
    caption=['Actual preparation-only compilation costs for both positive methods and three arithmetic microcases: ' ...
        '51 all-to-all and 24 line records. Top: CX count; bottom: two-qubit depth. All values are positive, ' ...
        'so the MATLAB variant uses an ordinary logarithmic axis (the verified Matplotlib original uses symlog). ' ...
        'Exact coincident points and every compiler seed are retained. Verification costs are excluded. ' ...
        'The prefix baseline is exponentially precompiled; the arithmetic baseline has finite determinant and value-lookup scope. ' ...
        'No asymptotic advantage is inferred.'];
    manifest.figures{end+1}=save_figure(f,outputDir,'matlab_fig02_preparation_resources_180mm',plotR,caption,provenance);

    % Figure 3: all 48 method/case traces, with descriptive summaries.
    plotP=P; plotP.infidelity_raw=1-plotP.fidelity;
    plotP.infidelity_nonnegative=max(0,plotP.infidelity_raw);
    plotP.infidelity_display=max(floorValue,plotP.infidelity_nonnegative);
    plotP.at_display_floor=plotP.infidelity_nonnegative<=floorValue;
    summary=table('Size',[10 5],'VariableTypes',{'string','double','double','double','double'}, ...
        'VariableNames',{'method','angle_bits','n_instances','median_infidelity','maximum_infidelity'});
    f=new_figure(180,100);
    for k=1:2
        ax=axes(f,'Position',[.115+(k-1)*.465 .27 .405 .50]); axis_style(ax); hold(ax,'on');
        for j=1:numel(caseOrder)
            pts=sortrows(plotP(plotP.instance_id==caseOrder(j) & plotP.method==methods(k),:),'angle_bits');
            plot(ax,pts.angle_bits,pts.infidelity_display,'-','Color',[.73 .73 .73],'LineWidth',.45);
        end
        med=zeros(1,5); worst=zeros(1,5);
        for bb=1:numel(bits)
            vals=plotP.infidelity_nonnegative(plotP.method==methods(k) & plotP.angle_bits==bits(bb));
            assert(numel(vals)==24); med(bb)=median(vals); worst(bb)=max(vals);
            row=(k-1)*5+bb;
            summary.method(row)=methods(k); summary.angle_bits(row)=bits(bb);
            summary.n_instances(row)=24; summary.median_infidelity(row)=med(bb);
            summary.maximum_infidelity(row)=worst(bb);
        end
        plot(ax,bits,max(floorValue,med),'-o','Color',colors(k,:),'LineWidth',1.35,'MarkerSize',3.8);
        plot(ax,bits,max(floorValue,worst),'--s','Color',colors(k,:),'LineWidth',1.05,'MarkerSize',3.8);
        set(ax,'YScale','log','TickLabelInterpreter','tex','YLim',[floorValue/1.8 .02],'XLim',[5.6 16.4], ...
            'XTick',bits,'YTick',10.^(-15:3:-3),'YGrid','on');
        xlabel(ax,'Rotation-grid bits b'); ylabel(ax,'Infidelity, 1 - F');
        title(ax,sprintf('(%c) %s','a'+k-1,labels{k}),'FontWeight','normal','FontSize',8.4);
    end
    annotation(f,'textbox',[.10 .88 .88 .07],'String', ...
        'Thin gray: every case       Solid circles: median       Dashed squares: maximum', ...
        'EdgeColor','none','HorizontalAlignment','center','FontSize',7.5,'Interpreter','none');
    footer(f,'Values at or below 1e-15 are shown at the floor; raw values remain in the CSV.',.105);
    footer(f,'Median and maximum describe the fixed suite; they are not confidence bounds.',.048);
    caption=['Sensitivity to rounding source rotation parameters to 2*pi/2^b, at b=6,8,10,12,16. ' ...
        'Every one of the 24 cases is retained per method. The modulo-3 oracle remains exact. ' ...
        'Solid and dashed curves are the descriptive median and maximum infidelity, respectively. ' ...
        'Values at or below 1e-15 are displayed at that floor only; raw values are exported. ' ...
        'The experiment is ideal parameter quantization, not Clifford+T synthesis or noise.'];
    manifest.figures{end+1}=save_figure(f,outputDir,'matlab_fig03_rotation_precision_180mm',plotP,caption,provenance);
    writetable(summary,fullfile(outputDir,'matlab_fig03_descriptive_summary.csv'));

    % Figure 4: actual shot counts and stored, independently audited CP95 CIs.
    f=new_figure(180,116); ax=axes(f,'Position',[.25 .22 .73 .62]); axis_style(ax); hold(ax,'on');
    cases=caseOrder(ismember(caseOrder,unique(W.instance_id))); plotW=W;
    plotW.display_y=zeros(height(W),1);
    for j=1:numel(cases), yline(ax,j,'Color',[.93 .93 .93],'LineWidth',.4); end
    for k=1:3
        for j=1:numel(cases)
            index=find(W.instance_id==cases(j) & W.method==methods(k)); assert(numel(index)==1);
            x=W.zero_frequency(index); low=W.ci_low(index); high=W.ci_high(index);
            y=j+offsets(k); plotW.display_y(index)=y;
            plot(ax,[low high],[y y],'-','Color',colors(k,:),'LineWidth',.9);
            plot(ax,[low low],[y-.055 y+.055],'-','Color',colors(k,:),'LineWidth',.7);
            plot(ax,[high high],[y-.055 y+.055],'-','Color',colors(k,:),'LineWidth',.7);
            plot(ax,x,y,markers{k},'Color',colors(k,:),'MarkerFaceColor',colors(k,:), ...
                'MarkerEdgeColor','w','MarkerSize',4.4,'LineWidth',.4);
        end
    end
    rowLabels=cell(numel(cases),1);
    for j=1:numel(cases), rowLabels{j}=case_label(cases(j),true); end
    set(ax,'YTick',1:numel(cases),'YTickLabel',rowLabels,'YDir','reverse', ...
        'YLim',[.4 numel(cases)+.6],'XLim',[-.025 1.035],'XTick',0:.25:1);
    xlabel(ax,'All-zero inverse-target witness frequency');
    title(ax,'Finite-shot phase-sensitive verification; 11 fixed cases','FontWeight','normal','FontSize',8.4);
    figure_legend(f,1:3,labels,colors,markers,[.10 .915 .88 .05]);
    footer(f,'8192 shots per circuit; exact 95% Clopper-Pearson intervals. U: uniform; W: weighted.',.045);
    caption=['Actual full-register inverse-target witness outcomes on the prespecified 11-case subset. ' ...
        'All 33 rows have 8192 shots. Horizontal bars are the stored two-sided 95% Clopper-Pearson intervals, ' ...
        'independently recomputed and verified in the numerical audit. All methods and cases are retained. ' ...
        'Endpoint intervals can be narrower than marker symbols. These are individual conditional measurement intervals, ' ...
        'not population or simultaneous confidence statements. Verifier resources remain separate from preparation costs.'];
    manifest.figures{end+1}=save_figure(f,outputDir,'matlab_fig04_finite_shot_witness_180mm',plotW,caption,provenance);

    manifest.status='EXECUTED_EXPORTS_COMPLETE_VISUAL_QA_PENDING';
    manifest.completed_at_utc=char(datetime('now','TimeZone','UTC','Format',"yyyy-MM-dd'T'HH:mm:ss'Z'"));
    write_json(fullfile(outputDir,'matlab_figure_manifest.json'),manifest);
    fprintf('Four MATLAB variants exported to %s. Visual inspection is still required.\n',outputDir);
catch exception
    manifest.status='FAILED_PARTIAL_OUTPUTS_RETAINED';
    manifest.error_identifier=exception.identifier; manifest.error_message=exception.message;
    write_json(fullfile(outputDir,'matlab_figure_manifest.json'),manifest);
    rethrow(exception);
end
end

function f=new_figure(widthMM,heightMM)
f=figure('Visible','off','Color','w','Units','centimeters', ...
    'Position',[1 1 widthMM/10 heightMM/10],'PaperUnits','centimeters', ...
    'PaperPosition',[0 0 widthMM/10 heightMM/10],'PaperSize',[widthMM/10 heightMM/10], ...
    'InvertHardcopy','off','DefaultAxesFontName','Arial','DefaultTextFontName','Arial');
end

function axis_style(ax)
set(ax,'FontSize',7.3,'FontName','Arial','LineWidth',.6,'Box','off', ...
    'XColor',[.2 .2 .2],'YColor',[.2 .2 .2],'TickLabelInterpreter','none');
end

function figure_legend(f,indices,labels,colors,markers,position)
ax=axes(f,'Position',[.01 .01 .01 .01],'Visible','off','Color','none'); hold(ax,'on');
handles=gobjects(1,numel(indices));
for j=1:numel(indices)
    k=indices(j); handles(j)=plot(ax,nan,nan,markers{k},'Color',colors(k,:), ...
        'MarkerFaceColor',colors(k,:),'MarkerSize',4.5,'LineStyle','none');
end
lg=legend(ax,handles,labels(indices),'Orientation','horizontal','Box','off','FontSize',7.2,'Interpreter','none');
set(lg,'Units','normalized','Position',position);
end

function footer(f,message,y)
annotation(f,'textbox',[.045 y .93 .042],'String',message,'EdgeColor','none', ...
    'HorizontalAlignment','center','VerticalAlignment','middle','FontSize',7.0,'Interpreter','none');
end

function label=case_label(id,withRegime)
parts=split(string(id),'__'); key=char(parts(1));
keys={'rank1_opposite','rank1_triplet','triangle','rank2_parallel4','cycle4','diamond', ...
    'k4','dual_diamond','dual_k4','cycle5','fan5','k5','loop_coloop','direct_sum','k4_permuted','k4_reoriented'};
values={'Rank-1 pair','Rank-1 triplet','Triangle','Parallel pairs','Cycle 4','Diamond', ...
    'K4','Dual diamond','Dual K4','Cycle 5','Fan 5','K5','Loop + coloop','Direct sum','K4, permuted','K4, reoriented'};
index=find(strcmp(keys,key)); assert(numel(index)==1,'Unknown fixed case ID.'); label=values{index};
if withRegime
    if parts(2)=="uniform", suffix='U'; else, suffix='W'; end
    label=[label ' (' suffix ')'];
end
end

function record=save_figure(f,outputDir,stem,plotData,caption,inputs)
drawnow;
axesList=findall(f,'Type','axes');
for j=1:numel(axesList)
    ax=axesList(j); if strcmp(ax.Visible,'off'), continue; end
    ax.Units='normalized'; p=ax.Position; margin=ax.TightInset;
    bounds=[p(1)-margin(1),p(2)-margin(2),p(1)+p(3)+margin(3),p(2)+p(4)+margin(4)];
    assert(all(bounds(1:2)>=-.002) && all(bounds(3:4)<=1.002), ...
        'Axis labels exceed canvas; partial exports retained for inspection.');
end
csvPath=fullfile(outputDir,[stem '_plot_data.csv']); writetable(plotData,csvPath);
write_text(fullfile(outputDir,[stem '_caption_en.txt']),caption);
pdfPath=fullfile(outputDir,[stem '.pdf']); svgPath=fullfile(outputDir,[stem '.svg']);
pngPath=fullfile(outputDir,[stem '.png']);
print(f,pdfPath,'-dpdf','-painters');
print(f,svgPath,'-dsvg','-painters');
print(f,pngPath,'-dpng','-r450');
paths={pdfPath,svgPath,pngPath,csvPath}; files=cell(1,numel(paths));
for j=1:numel(paths)
    info=dir(paths{j}); assert(~isempty(info) && info.bytes>100,'Export missing or unexpectedly empty.');
    files{j}=struct('path',paths{j},'sha256',sha256_file(paths{j}),'bytes',info.bytes);
end
record=struct('figure_id',stem,'generator','MATLAB','files',{files},'inputs',inputs, ...
    'automatic_canvas_check','PASS','visual_qa','NOT_PERFORMED', ...
    'caption',caption,'precision_note','Plot exports do not certify editable SVG text until inspected');
write_json(fullfile(outputDir,[stem '_provenance.json']),record); close(f);
end

function hash=sha256_file(path)
fid=fopen(path,'rb'); assert(fid>=0,'Cannot read hash input: %s',path);
cleanup=onCleanup(@() fclose(fid)); bytes=fread(fid,Inf,'*uint8'); %#ok<NASGU>
engine=javaMethod('getInstance','java.security.MessageDigest','SHA-256');
engine.update(typecast(bytes,'int8')); raw=typecast(engine.digest(),'uint8');
hash=lower(reshape(dec2hex(raw,2).',1,[]));
end

function write_json(path,value)
write_text(path,jsonencode(value));
end

function write_text(path,value)
fid=fopen(path,'w','n','UTF-8'); assert(fid>=0,'Cannot write output: %s',path);
cleanup=onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',char(value));
end
