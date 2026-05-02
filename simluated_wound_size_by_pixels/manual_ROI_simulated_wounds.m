clc, close all, clear all;

% Execute the main function
create_roi_masks();

function create_roi_masks()
    % ---- User Settings ----
    rootPath = './simulated_wounds'; 
    overwrite = false; 
    % -----------------------

    parentDirFiles = dir(rootPath);
    parentDirFlags = [parentDirFiles.isdir] & ~startsWith({parentDirFiles.name}, '.');
    woundFolders = parentDirFiles(parentDirFlags);

    if isempty(woundFolders)
        error('No folders starting with "wounds_" found in the root path.');
    end

    % --- Create Interactive Figure ---
    hFig = figure('Name', 'Multi-Object ROI Tool (Robust Transparency)', ...
                  'NumberTitle', 'off', ...
                  'MenuBar', 'none', ...
                  'Toolbar', 'none', ...
                  'WindowState', 'maximized', ...
                  'Renderer', 'opengl'); % 強制使用 OpenGL 渲染增加穩定性
    
    hAx = axes('Parent', hFig, 'Units', 'normalized', 'Position', [0.05 0.1 0.9 0.8]);
    
    set(hFig, 'KeyPressFcn', @keyHandler);
    set(hFig, 'WindowScrollWheelFcn', @(src, evt) scrollZoomHandler(src, evt, hAx)); 
    
    userAction = ''; 
    
    uiwait(msgbox({'操作說明：'; ...
                   '1. 紅色標記 Reference，綠色標記各個 Wound。'; ...
                   '2. 標記時若遮罩變色，屬渲染問題，請完成標記後觀察。'; ...
                   ''; ...
                   '快捷鍵：'; ...
                   ' Ctrl + 滾輪：縮放（標記中亦可使用）'; ...
                   ' n：下一個物件 / 資料夾'; ...
                   ' r：重畫當前物件'; ...
                   ' q：儲存並退出'}, '操作指引', 'modal'));

    for i = 1:numel(woundFolders)
        woundIDFolderName = woundFolders(i).name;
        woundIDPath = fullfile(rootPath, woundIDFolderName);
        
        tokens = regexp(woundIDFolderName, 'wounds_(.*)', 'tokens');
        if isempty(tokens), continue; end
        woundIDs = tokens{1}{1}; 
        objNames = [{'ref'}, num2cell(woundIDs)];
        
        tsFiles = dir(woundIDPath);
        tsFlags = [tsFiles.isdir] & ~startsWith({tsFiles.name}, '.');
        tsFolders = tsFiles(tsFlags);
        
        for j = 1:numel(tsFolders)
            currentTSName = tsFolders(j).name;
            currentFolderPath = fullfile(woundIDPath, currentTSName);
            imgPath = fullfile(currentFolderPath, 'color.png');
            
            if ~exist(imgPath, 'file'), continue; end
            if ~overwrite && exist(fullfile(currentFolderPath, 'mask_ref.png'), 'file')
                fprintf('Skipping processed folder: %s/%s\n', woundIDFolderName, currentTSName);
                continue;
            end

            I = imread(imgPath);
            cla(hAx);
            hImg = imshow(I, 'Parent', hAx);
            hold(hAx, 'on');
            
            hPolys = cell(1, length(objNames));
            stepIdx = 1;
            
            while stepIdx <= length(objNames) && ishandle(hFig)
                currentName = objNames{stepIdx};
                titleColor = 'g'; if stepIdx == 1, titleColor = 'r'; end
                polyColor = 'g'; if stepIdx == 1, polyColor = 'r'; end
                
                baseTitle = sprintf('Folder: %s | TS: %s | Drawing: %s', ...
                            woundIDFolderName, currentTSName, currentName);
                title(hAx, baseTitle, 'Color', titleColor, 'Interpreter', 'none');

                userAction = 'drawing';
                try
                    % ---- 關鍵優化：強制設定 FaceAlpha 與 FaceVisible ----
                    hPolys{stepIdx} = drawpolygon('Parent', hAx, ...
                        'Color', polyColor, ...
                        'LineWidth', 1, ...
                        'FaceAlpha', 0.25, ...  % 強制維持透明度，避免變成實心綠色
                        'StripeColor', 'none'); % 關閉條紋減少渲染計算
                    
                    title(hAx, [baseTitle, ' | [n] Next | [r] Redraw'], 'Color', titleColor);
                    uiwait(hFig); 
                catch
                    break; 
                end
                
                if strcmp(userAction, 'next')
                    stepIdx = stepIdx + 1;
                elseif strcmp(userAction, 'redraw')
                    if ~isempty(hPolys{stepIdx}) && isvalid(hPolys{stepIdx})
                        delete(hPolys{stepIdx});
                        hPolys{stepIdx} = []; % 清空變數防止遺留影響
                    end
                elseif strcmp(userAction, 'quit')
                    saveAllMasks(hPolys, objNames, hImg, currentFolderPath);
                    if ishandle(hFig), close(hFig); end
                    return;
                end
            end
            
            if ishandle(hFig)
                saveAllMasks(hPolys, objNames, hImg, currentFolderPath);
            end
        end
    end
    
    if ishandle(hFig), close(hFig); end
    fprintf('All labeling tasks completed.\n');

    % --- Helper Functions ---
    function scrollZoomHandler(src, evt, ax)
        modifiers = get(src, 'CurrentModifier');
        if any(ismember(modifiers, 'control'))
            if ~ishandle(ax), return; end
            hImgObj = findobj(ax, 'Type', 'image');
            if isempty(hImgObj), return; end
            
            [imgH, imgW, ~] = size(hImgObj.CData);
            C = ax.CurrentPoint(1, 1:2);
            zoomFactor = 1.2; 
            if evt.VerticalScrollCount > 0, f = zoomFactor; else, f = 1/zoomFactor; end
            
            curXLim = ax.XLim; curYLim = ax.YLim;
            newXLim = C(1) + (curXLim - C(1)) * f;
            newYLim = C(2) + (curYLim - C(2)) * f;
            
            % Constraints
            if (newXLim(2) - newXLim(1)) > imgW, newXLim = [0.5, imgW+0.5]; end
            if (newYLim(2) - newYLim(1)) > imgH, newYLim = [0.5, imgH+0.5]; end
            if newXLim(1) < 0.5, newXLim = newXLim - (newXLim(1)-0.5); end
            if newXLim(2) > imgW+0.5, newXLim = newXLim - (newXLim(2)-(imgW+0.5)); end
            if newYLim(1) < 0.5, newYLim = newYLim - (newYLim(1)-0.5); end
            if newYLim(2) > imgH+0.5, newYLim = newYLim - (newYLim(2)-(imgH+0.5)); end
            
            set(ax, 'XLim', newXLim, 'YLim', newYLim);
            drawnow limitrate; % 限制更新率，避免黑畫面
        end
    end

    function keyHandler(~, evt)
        switch lower(evt.Key)
            case 'n', userAction = 'next'; uiresume(hFig);
            case 'r', userAction = 'redraw'; uiresume(hFig);
            case 'q', userAction = 'quit'; uiresume(hFig);
        end
    end

    function saveAllMasks(polyCell, names, imgH, folderPath)
        for k = 1:length(polyCell)
            p = polyCell{k};
            if ~isempty(p) && isvalid(p)
                maskName = sprintf('mask_%s.png', names{k});
                maskData = uint8(createMask(p, imgH)) * 255;
                imwrite(maskData, fullfile(folderPath, maskName));
            end
        end
        fprintf('Saved masks to: %s\n', folderPath);
    end
end