clc, close all, clear all;

% 執行主函數
create_roi_masks();

function create_roi_masks()
    % ---- 使用者設定變數 ----
    % 程式會搜尋執行路徑下的所有子資料夾 (如 shape1, shape2)
    rootPath = './regular_shape_for_validation/10x5_rectangle'; 
    % 設定是否覆寫已存在的 Mask (true: 強制重畫, false: 若已有檔案則跳過)
    overwrite = false; 
    % -----------------------

    % 取得當前路徑下所有資料夾
    allFiles = dir(rootPath);
    % 過濾掉不是資料夾的項目，以及隱藏資料夾 (.)
    dirFlags = [allFiles.isdir] & ~startsWith({allFiles.name}, '.');
    subFolders = allFiles(dirFlags);

    if isempty(subFolders)
        error('在當前路徑找不到子資料夾，請檢查目錄結構。');
    end

    % --- 建立互動視窗 ---
    hFig = figure('Name', 'ROI 標記工具 (含縮放功能)', ...
                  'NumberTitle', 'off', ...
                  'MenuBar', 'none', ...
                  'Toolbar', 'none');
    
    % 初始化座標軸 (Axes)
    hAx = axes('Parent', hFig, 'Units', 'normalized', 'Position', [0.05 0.1 0.9 0.8]);
    
    % 設定回調函數 (Callbacks)
    set(hFig, 'KeyPressFcn', @keyHandler);
    set(hFig, 'WindowScrollWheelFcn', @(src, evt) scrollZoomHandler(src, evt, hAx)); 
    
    idx = 1;
    userAction = '';
    
    % 顯示操作指引
    uiwait(msgbox({'操作說明：'; ...
                   '1. 畫第一個多邊形 (Reference - 紅色)'; ...
                   '2. 畫第二個多邊形 (Object - 綠色)'; ...
                   ''; ...
                   '快捷鍵：'; ...
                   ' Ctrl + 滾輪：縮放影像'; ...
                   ' n：下一個資料夾 (儲存 Mask)'; ...
                   ' r：重畫目前影像'; ...
                   ' q：儲存並結束程式'}, '操作指引', 'modal'));

    while idx <= numel(subFolders) && ishandle(hFig)
        currentFolderName = subFolders(idx).name;
        currentFolderPath = fullfile(rootPath, currentFolderName);
        imgPath = fullfile(currentFolderPath, 'color.png');
        
        % 檢查檔案路徑
        maskRefPath = fullfile(currentFolderPath, 'mask_ref.png');
        maskObjPath = fullfile(currentFolderPath, 'mask_obj.png');
        
        % ---- 檢查是否需要執行標記 (Overwrite Logic) ----
        if ~overwrite && exist(maskRefPath, 'file') && exist(maskObjPath, 'file')
            fprintf('跳過已存在遮罩的資料夾: %s\n', currentFolderName);
            idx = idx + 1;
            continue;
        end

        % 檢查影像來源是否存在
        if ~exist(imgPath, 'file')
            fprintf('跳過資料夾 %s: 找不到 color.png\n', currentFolderName);
            idx = idx + 1;
            continue;
        end

        % 讀取並顯示影像
        I = imread(imgPath);
        cla(hAx);
        hImg = imshow(I, 'Parent', hAx);
        hold(hAx, 'on');
        
        hPoly1 = []; hPoly2 = [];
        userAction = 'draw_poly1';

        while ishandle(hFig)
            % 步驟 1: 畫參考物 (Ref)
            if strcmp(userAction, 'draw_poly1')
                title(hAx, sprintf('[%d/%d] 畫參考物 REF (紅色) - %s', idx, numel(subFolders), currentFolderName), 'Interpreter', 'none');
                try 
                    hPoly1 = drawpolygon('Parent', hAx, 'Color', 'r', 'LineWidth', 1.5); 
                catch
                    hPoly1 = [];
                end
                userAction = 'draw_poly2';
            end

            % 步驟 2: 畫目標物 (Obj)
            if strcmp(userAction, 'draw_poly2')
                title(hAx, sprintf('[%d/%d] 畫目標物 OBJ (綠色) - %s', idx, numel(subFolders), currentFolderName), 'Interpreter', 'none');
                try 
                    hPoly2 = drawpolygon('Parent', hAx, 'Color', 'g', 'LineWidth', 1.5); 
                catch
                    hPoly2 = [];
                end
                userAction = 'wait';
            end
            
            if strcmp(userAction, 'wait')
                title(hAx, '完成標記！按 [n] 存檔並繼續 / [r] 重畫', 'Color', [0 0.5 0]);
                uiwait(hFig); 
            end
            
            % 指令處理
            if strcmp(userAction, 'next')
                saveDualMasks(hPoly1, hPoly2, hImg, currentFolderPath);
                idx = idx + 1;
                break; 
            elseif strcmp(userAction, 'redraw')
                if isvalid(hPoly1), delete(hPoly1); end
                if isvalid(hPoly2), delete(hPoly2); end
                cla(hAx);
                hImg = imshow(I, 'Parent', hAx);
                userAction = 'draw_poly1';
            elseif strcmp(userAction, 'quit')
                saveDualMasks(hPoly1, hPoly2, hImg, currentFolderPath);
                if ishandle(hFig), close(hFig); end
                return;
            end
        end
    end
    
    if ishandle(hFig), close(hFig); end
    fprintf('所有標記任務已完成。\n');

    % --- 內建函數 ---
    function scrollZoomHandler(src, evt, ax)
        modifiers = get(src, 'CurrentModifier');
        if any(ismember(modifiers, 'control'))
            if ~ishandle(ax), return; end
            C = ax.CurrentPoint(1, 1:2);
            zoomFactor = 1.25;
            f = (evt.VerticalScrollCount > 0) * zoomFactor + (evt.VerticalScrollCount <= 0) * (1/zoomFactor);
            xLim = ax.XLim; yLim = ax.YLim;
            set(ax, 'XLim', C(1) + (xLim - C(1)) * f, 'YLim', C(2) + (yLim - C(2)) * f);
            drawnow limitrate;
        end
    end

    function keyHandler(~, evt)
        switch lower(evt.Key)
            case 'n', userAction = 'next'; uiresume(hFig);
            case 'r', userAction = 'redraw'; uiresume(hFig);
            case 'q', userAction = 'quit'; uiresume(hFig);
        end
    end

    function saveDualMasks(p1, p2, imgH, folderPath)
        if ~isempty(p1) && isvalid(p1)
            imwrite(uint8(createMask(p1, imgH))*255, fullfile(folderPath, 'mask_ref.png'));
        end
        if ~isempty(p2) && isvalid(p2)
            imwrite(uint8(createMask(p2, imgH))*255, fullfile(folderPath, 'mask_obj.png'));
        end
        fprintf('已儲存遮罩至: %s\n', folderPath);
    end
end