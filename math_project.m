clc;
clear;
close all;

% Load the dataset from the "datasets" folder next to this script.
% If it is not there, ask the user to pick the CSV file.
script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir)
    script_dir = pwd;
end
data_file = fullfile(script_dir, 'datasets', 'all_combined_NO_MAG_VALUES.csv');

if ~isfile(data_file)
    [file,path] = uigetfile('*.csv', 'Select all_combined_NO_MAG_VALUES.csv');
    if isequal(file,0)
        error('No dataset selected');
    end
    data_file = fullfile(path,file);
end

data = readtable(data_file);

disp('Dataset loaded successfully');

disp('Column names in dataset:');
disp(data.Properties.VariableNames);

ax = data.accX;
ay = data.accY;
az = data.accZ;

gx = data.gyroX;
gy = data.gyroY;
gz = data.gyroZ;

ax = fillmissing(ax,'linear');
ay = fillmissing(ay,'linear');
az = fillmissing(az,'linear');

gx = fillmissing(gx,'linear');
gy = fillmissing(gy,'linear');
gz = fillmissing(gz,'linear');

ax(isinf(ax)) = 0;
ay(isinf(ay)) = 0;
az(isinf(az)) = 0;

gx(isinf(gx)) = 0;
gy(isinf(gy)) = 0;
gz(isinf(gz)) = 0;

disp('Missing values handled');

Ar = sqrt(ax.^2 + ay.^2 + az.^2);

Gr = sqrt(gx.^2 + gy.^2 + gz.^2);

fs = 20;

dt = 1/fs;

J = [0; diff(Ar)/dt];

Ar = smoothdata(Ar,'movmean',15);

Gr = smoothdata(Gr,'movmean',15);

J = smoothdata(J,'movmean',15);

Ar = zscore(Ar);

Gr = zscore(Gr);

J = zscore(J);

disp('Signals normalized');

e1 = mean(abs(Ar));

e2 = mean(abs(Gr));

e3 = mean(abs(J));

total_e = e1 + e2 + e3;

w1 = e1 / total_e;

w2 = e2 / total_e;

w3 = e3 / total_e;

fprintf('Acceleration Weight : %.4f\n',w1);
fprintf('Gyroscope Weight    : %.4f\n',w2);
fprintf('Jerk Weight         : %.4f\n',w3);

F = w1*Ar + w2*Gr + w3*J;

F = zscore(F);

disp('Unified feature created');

window_size = 128;

step_size = 64;

num_windows = floor((length(F)-window_size)/step_size);

feature_matrix = zeros(num_windows,12);

for wi = 1:num_windows

    idx = (wi-1)*step_size + 1;

    segF = F(idx:idx+window_size-1);

    segJ = J(idx:idx+window_size-1);

    stdF = std(segF);

    rmsF = rms(segF);

    energyF = sum(segF.^2);

    jerk_rms = rms(segJ);

    kurtF = kurtosis(segF);

    iqrF = iqr(segF);

    madF = mad(segF,1);

    zero_cross = sum(abs(diff(segF > 0)));

    prob = abs(segF).^2;

    prob = prob / (sum(prob)+eps);

    entropyF = -sum(prob .* log2(prob + eps));

    segF_detrend = detrend(segF);

    Y = fft(segF_detrend);

    P2 = abs(Y/window_size);

    P1 = P2(1:window_size/2+1);

    P1(2:end-1) = 2*P1(2:end-1);

    f = fs*(0:(window_size/2))/window_size;

    [~,idxf] = max(P1);

    dominant_freq = f(idxf);

    spectral_energy = sum(P1.^2);

    spectral_entropy = -sum( ...
        (P1/sum(P1+eps)) .* ...
        log2(P1/sum(P1+eps)+eps));

    feature_matrix(wi,:) = [ ...
        stdF ...
        rmsF ...
        energyF ...
        jerk_rms ...
        dominant_freq ...
        spectral_energy ...
        entropyF ...
        spectral_entropy ...
        kurtF ...
        iqrF ...
        madF ...
        zero_cross];
end

disp('Feature matrix created');

fprintf('Rows = %d\n',size(feature_matrix,1));
fprintf('Cols = %d\n',size(feature_matrix,2));

X = zscore(feature_matrix);

[coeff,score,~,~,explained] = pca(X);

cum_exp = cumsum(explained);

n_comp = find(cum_exp >= 90,1);

X_pca = score(:,1:n_comp);

fprintf('Retained Components = %d\n',n_comp);
fprintf('Variance Retained = %.2f%%\n',cum_exp(n_comp));

outlier_scores = sum(abs(zscore(X_pca)),2);

threshold = quantile(outlier_scores,0.95);

keep_idx = outlier_scores < threshold;

X_clean = X_pca(keep_idx,:);

fprintf('Original Samples  : %d\n',size(X_pca,1));
fprintf('Remaining Samples : %d\n',size(X_clean,1));

best_score = -inf;

best_k = 4;

best_labels = [];

disp('Searching best cluster count');

max_spectral_samples = 5000;

N = size(X_clean,1);

if N > max_spectral_samples

    fprintf('Large dataset detected (%d samples)\n',N);

    fprintf('Subsampling to %d samples\n', ...
        max_spectral_samples);

    rng(42);

    sub_idx = randperm(N,max_spectral_samples);

    X_spectral = X_clean(sub_idx,:);

else

    X_spectral = X_clean;

end

for k = 4:8

    try

        labels_sub = spectralcluster( ...
            X_spectral, ...
            k, ...
            'Distance','euclidean', ...
            'NumNeighbors',20, ...
            'LaplacianNormalization','randomwalk');

        sil = mean(silhouette(X_spectral,labels_sub));

        eva_db = evalclusters( ...
            X_spectral, ...
            labels_sub, ...
            'DaviesBouldin');

        db = eva_db.CriterionValues;

        eva_ch = evalclusters( ...
            X_spectral, ...
            labels_sub, ...
            'CalinskiHarabasz');

        ch = eva_ch.CriterionValues;

        combined_score = ...
            (2*sil) + ...
            (1/db) + ...
            0.001*log(ch);

        fprintf(['K = %d | Sil = %.4f | DB = %.4f ' ...
            '| CH = %.2f\n'], ...
            k,sil,db,ch);

        if combined_score > best_score

            best_score = combined_score;

            best_k = k;

            centroids = zeros(k,size(X_spectral,2));

            for c = 1:k

                centroids(c,:) = mean( ...
                    X_spectral(labels_sub==c,:),1);

            end

            D = pdist2(X_clean,centroids,'euclidean');

            [~,best_labels] = min(D,[],2);

        end

    catch ME

        fprintf('K = %d FAILED\n',k);

        disp(ME.message);

    end
end

cluster_labels = best_labels;

X_final = X_clean;

if isempty(cluster_labels)

    error('Spectral clustering failed');

end

disp('Final clustering completed');

sil_score = mean( ...
    silhouette(X_final,cluster_labels));

eva_db_final = evalclusters( ...
    X_final, ...
    cluster_labels, ...
    'DaviesBouldin');

db_index = eva_db_final.CriterionValues;

eva_ch_final = evalclusters( ...
    X_final, ...
    cluster_labels, ...
    'CalinskiHarabasz');

ch_index = eva_ch_final.CriterionValues;

fprintf('Best K                 : %d\n',best_k);
fprintf('Silhouette Score       : %.4f\n',sil_score);
fprintf('Davies-Bouldin Index   : %.4f\n',db_index);
fprintf('Calinski-Harabasz      : %.4f\n',ch_index);

max_display = min(300,size(X_final,1));

idx_display = round( ...
    linspace(1,size(X_final,1),max_display));

W_sub = exp( ...
    -pdist2( ...
    X_final(idx_display,:), ...
    X_final(idx_display,:), ...
    'euclidean').^2);

figure( ...
'Name','ADVANCED IMU FAULT DETECTION DASHBOARD', ...
'NumberTitle','off', ...
'Position',[50 50 1700 950]);

subplot(3,3,1);
plot(F,'LineWidth',1);
title('Unified Fault Signature');
xlabel('Sample');
ylabel('Amplitude');
grid on;

subplot(3,3,2);
plot(f,P1,'LineWidth',1);
title('FFT Spectrum');
xlabel('Frequency (Hz)');
ylabel('Magnitude');
grid on;

subplot(3,3,3);
scatter( ...
    X_final(:,1), ...
    X_final(:,2), ...
    20, ...
    cluster_labels, ...
    'filled');
title('PCA Feature Space');
xlabel('PC1');
ylabel('PC2');
colorbar;
grid on;

subplot(3,3,4);
gscatter( ...
    X_final(:,1), ...
    X_final(:,2), ...
    cluster_labels);
title('Spectral Clustering');
xlabel('PC1');
ylabel('PC2');
grid on;

subplot(3,3,5);
scatter3( ...
    X_final(:,1), ...
    X_final(:,2), ...
    X_final(:,3), ...
    25, ...
    cluster_labels, ...
    'filled');
title('3D Cluster Visualization');
xlabel('PC1');
ylabel('PC2');
zlabel('PC3');
grid on;

subplot(3,3,6);
imagesc(W_sub);
title('Similarity Matrix');
xlabel('Samples');
ylabel('Samples');
colorbar;

subplot(3,3,7);
plot(cluster_labels,'LineWidth',1.5);
title('Cluster Evolution');
xlabel('Window');
ylabel('Cluster');
ylim([0 best_k+1]);
grid on;

subplot(3,3,8);
histogram(cluster_labels,best_k);
title('Cluster Distribution');
xlabel('Cluster');
ylabel('Count');
grid on;

subplot(3,3,9);
silhouette(X_final,cluster_labels);
title('Silhouette Plot');

sgtitle( ...
'IMU FAULT DETECTION USING SPECTRAL CLUSTERING', ...
'FontSize',14, ...
'FontWeight','bold');

figure( ...
'Name','EXTENDED PC CLUSTER VIEWS', ...
'NumberTitle','off', ...
'Position',[50 50 1700 450]);

subplot(1,4,1);
gscatter( ...
    X_final(:,1), ...
    X_final(:,3), ...
    cluster_labels);
title('PC1 vs PC3');
xlabel('PC1 - Intensity');
ylabel('PC3 - Suddenness');
grid on;

subplot(1,4,2);
gscatter( ...
    X_final(:,2), ...
    X_final(:,3), ...
    cluster_labels);
title('PC2 vs PC3');
xlabel('PC2 - Motion Type');
ylabel('PC3 - Suddenness');
grid on;

subplot(1,4,3);
if n_comp >= 4
    gscatter( ...
        X_final(:,1), ...
        X_final(:,4), ...
        cluster_labels);
    title('PC1 vs PC4');
    xlabel('PC1 - Intensity');
    ylabel('PC4 - Frequency Pattern');
else
    text(0.5,0.5,'PC4 Not Available', ...
        'HorizontalAlignment','center');
    title('PC1 vs PC4 - N/A');
end
grid on;

subplot(1,4,4);
if n_comp >= 5
    gscatter( ...
        X_final(:,2), ...
        X_final(:,5), ...
        cluster_labels);
    title('PC2 vs PC5');
    xlabel('PC2 - Motion Type');
    ylabel('PC5 - Irregularity');
else
    text(0.5,0.5,'PC5 Not Available', ...
        'HorizontalAlignment','center');
    title('PC2 vs PC5 - N/A');
end
grid on;

sgtitle( ...
'EXTENDED PC CLUSTER VIEWS', ...
'FontSize',14, ...
'FontWeight','bold');

results = array2table(X_final);

results.Cluster = cluster_labels;

writetable( ...
    results, ...
    'optimized_fault_detection_results.csv');

disp('Results saved successfully');

disp('File : optimized_fault_detection_results.csv');

disp('Pipeline completed successfully');

fprintf(['Final Best K ' ...
    '' ...
    '          : %d\n'],best_k);

fprintf('Final Silhouette Score : %.4f\n',sil_score);

fprintf('Final DB Index         : %.4f\n',db_index);

fprintf('Final CH Index         : %.4f\n',ch_index);