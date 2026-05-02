clc; clear; close all;

% ---- 使用者設定區 ----
rootPath = './simulated_wounds/'; 
actual_ref_area = input('請輸入參考物 (mask_ref) 的實際面積 (例如單位為 cm^2): ');
% --------------------

fileList = dir(fullfile(rootPath, '**/mask_ref.png'));
results = struct('WoundID', {}, 'Timestamp', {}, 'ObjectID', {}, 'PixelCount', {}, 'EstimatedArea', {}, 'FullPath', {});
count = 1;

fprintf('\n開始處理巢狀資料夾分析...\n');

for k = 1:numel(fileList)
    currentPath = fileList(k).folder; 
    [parentPath, timestampFolder] = fileparts(currentPath);
    [~, parentFolderName] = fileparts(parentPath);
    
    tokens = regexp(parentFolderName, 'wounds_(.*)', 'tokens');
    if isempty(tokens), continue; end
    woundIDs = tokens{1}{1}; 
    
    refPath = fullfile(currentPath, 'mask_ref.png');
    if ~exist(refPath, 'file'), continue; end
    
    maskRef = imread(refPath) > 0;
    refPixelCount = nnz(maskRef);
    if refPixelCount == 0, continue; end
    
    pixel_ratio = actual_ref_area / refPixelCount;
    
    % 紀錄參考物
    results(count).WoundID = parentFolderName;
    results(count).Timestamp = timestampFolder;
    results(count).ObjectID = '0_Reference'; 
    results(count).PixelCount = refPixelCount;
    results(count).EstimatedArea = actual_ref_area;
    results(count).FullPath = currentPath;
    count = count + 1;
    
    for i = 1:length(woundIDs)
        currentID = woundIDs(i);
        objFileName = sprintf('mask_%s.png', currentID);
        objPath = fullfile(currentPath, objFileName);
        
        if exist(objPath, 'file')
            maskObj = imread(objPath) > 0;
            objPixelCount = nnz(maskObj);
            estimated_obj_area = objPixelCount * pixel_ratio;
            
            results(count).WoundID = parentFolderName;
            results(count).Timestamp = timestampFolder;
            results(count).ObjectID = ['Wound_', currentID]; % 改為 Wound_X 格式
            results(count).PixelCount = objPixelCount;
            results(count).EstimatedArea = estimated_obj_area;
            results(count).FullPath = currentPath;
            count = count + 1;
        end
    end
end

% --- 關鍵修改：重新調整排序邏輯 ---
if ~isempty(results)
    finalTable = struct2table(results);
    
    % 修改處：將 ObjectID 的優先順序提高到 Timestamp 之前
    % 排序順序：WoundID -> ObjectID -> Timestamp
    finalTable = sortrows(finalTable, {'WoundID', 'ObjectID', 'Timestamp'});
    
    disp(' ');
    disp('--- 最終分析結果 (同一物件已相連) ---');
    disp(finalTable(:, {'WoundID', 'ObjectID', 'Timestamp', 'EstimatedArea'}));
    
    outputName = 'simulated_wounds.xlsx';
    writetable(finalTable, outputName);
    fprintf('\n分析完成！所有同 ID 的物件已排列在一起。結果儲存至：%s\n', outputName);
else
    disp('未找到相關遮罩檔案。');
end