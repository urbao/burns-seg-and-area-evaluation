clc; clear; close all;

% ---- 使用者設定區 ----
% 使用 '**' 讓 dir 進行遞迴搜尋
rootPath = './regular_shape_for_validation/'; 
actual_ref_area = input('請輸入參考物 (mask_ref) 的實際面積 (例如單位為 cm^2): ');
% --------------------

% 使用遞迴搜尋 (Recursive Search) 找出所有名為 mask_ref.png 的檔案
% 這會自動深入所有層級的子資料夾
fileList = dir(fullfile(rootPath, '**/mask_ref.png'));

% 初始化結果儲存
results = struct('FolderName', {}, 'Path', {}, 'RefPixels', {}, 'ObjPixels', {}, 'EstimatedArea', {});

fprintf('\n開始遞迴處理所有資料夾...\n');
fprintf('------------------------------------------------------------\n');

for k = 1:numel(fileList)
    % 取得該 mask_ref.png 所在的資料夾路徑
    folderPath = fileList(k).folder;
    [~, folderName] = fileparts(folderPath);
    
    refPath = fullfile(folderPath, 'mask_ref.png');
    objPath = fullfile(folderPath, 'mask_obj.png');
    
    % 確認對應的 mask_obj.png 是否也存在於同一資料夾
    if exist(objPath, 'file')
        % 讀取 Mask (轉換為 logical 型態)
        maskRef = imread(refPath) > 0;
        maskObj = imread(objPath) > 0;
        
        % 計算白色像素數量 (Pixel Count)
        refPixelCount = nnz(maskRef);
        objPixelCount = nnz(maskObj);
        
        if refPixelCount > 0
            % 比例換算邏輯
            pixel_ratio = actual_ref_area / refPixelCount;
            estimated_obj_area = objPixelCount * pixel_ratio;
            
            % 紀錄結果
            results(end+1).FolderName = folderName;
            results(end).Path = folderPath; % 紀錄完整路徑以利追蹤
            results(end).RefPixels = refPixelCount;
            results(end).ObjPixels = objPixelCount;
            results(end).EstimatedArea = estimated_obj_area;
            
            fprintf('Found in: %s | 估算面積: %.4f\n', folderName, estimated_obj_area);
        else
            fprintf('Skipping %s: mask_ref 無效 (像素值為 0)\n', folderName);
        end
    else
        % 如果只有 ref 沒有 obj，視為不完整標記
        fprintf('Skipping %s: 缺少對應的 mask_obj.png\n', folderName);
    end
end

% 將結果轉換為 Table 並顯示
if ~isempty(results)
    finalTable = struct2table(results);
    disp(' ');
    disp('--- 最終計算結果摘要 (遞迴搜尋) ---');
    % 隱藏路徑欄位僅顯示名稱與數值 (選用)
    disp(finalTable(:, {'FolderName', 'RefPixels', 'ObjPixels', 'EstimatedArea'}));
    
    % 儲存為 CSV
    writetable(finalTable, 'area_estimation_results_recursive.xlsx');
    fprintf('\n結果已儲存至 area_estimation_results_recursive.xlsx\n');
else
    disp('未找到任何包含 mask_ref.png 與 mask_obj.png 的資料夾。');
end