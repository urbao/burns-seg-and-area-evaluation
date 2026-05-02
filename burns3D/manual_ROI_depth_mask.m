%{
- Function: Reading the Env images, and allow user
to select the polygon mask for burn wound(s)
- Input: Env images
- Output: binary mask of burn wound section named Depth_Mask.png
%}
clc;
clear;
close all;

%%% Set root path
root_path = './data/multi_frames/wound_D/';
%%% Set overwrite flag
%%% true: Always ask user to draw mask, overriding existing ones
%%% false: Only ask user if Depth_Mask.png DOES NOT exist
overwrite = true; 
%%% Traverse folders
traverseFolder(root_path, overwrite);

function traverseFolder(currentFolder, overwrite)
    %%% This function will traverse the current folder and its sub-folders
    contents = dir(currentFolder);
    required_files = {'color.png', 'depth.png'};
    
    % Check if the Depth_Mask.png already exists
    mask_exists = ismember('Depth_Mask.png', {contents.name});
    
    if mask_exists && ~overwrite
        fprintf("Depth_Mask.png already exists in %s. Skipping...\n", currentFolder);
    % Check if required files exist to process
    elseif all(ismember(required_files, {contents.name}))
        % Create filePath for the RGB image
        envfilePath = fullfile(currentFolder, 'color.png');        
        
        % Read the image
        EnvImg = imread(envfilePath);
        img_h = size(EnvImg, 1);
        img_w = size(EnvImg, 2);
        
        %%% Create full-screen figure for manual ROI
        %%% FIX: Force 'opengl' renderer to prevent transparency loss and UI bugs
        fig = figure('WindowState', 'maximized', ...
                     'Name', currentFolder, ...
                     'NumberTitle', 'off', ...
                     'Renderer', 'opengl');
        
        %%% Setup keyboard press callback for the figure
        set(fig, 'WindowKeyPressFcn', @keyPressHandler);
        
        clf(fig);
        ax = axes('Parent', fig);
        imshow(EnvImg, 'Parent', ax);
        
        % Update instruction title
        title_str = 'Draw & double-click. Adjust points. Keys: [n] Next, [a] Append, [r] Restart';
        title(ax, title_str, 'Interpreter', 'none', 'FontSize', 14);
        
        % Set strict axes limits to prevent zooming/panning outside the image
        set(ax, 'XLim', [0.5, img_w + 0.5], 'YLim', [0.5, img_h + 0.5]);
        
        % Enable custom Ctrl + Scroll zoom behavior
        set(fig, 'WindowScrollWheelFcn', @(src, evnt) zoomScroll(src, evnt, ax, img_w, img_h));
        
        total_BW = false(img_h, img_w);
        satisfied = false;
        
        while ~satisfied
            % Draw polygon (Script pauses here until user double-clicks to finish shape)
            h_poly = drawpolygon(ax, 'Color', 'r', ...
                                     'FaceAlpha', 0.25, ...
                                     'LineWidth', 1.5, ...
                                     'StripeColor', 'none');
            
            % Clear previous user data and wait for key press (n, a, r)
            set(fig, 'UserData', ''); 
            
            % uiwait keeps the UI interactive (allows dragging vertices) 
            % until uiresume is called by the keyPressHandler
            uiwait(fig); 
            
            key = get(fig, 'UserData');
            
            if strcmp(key, 'n')
                % Key 'n': Combine current polygon, save, and move to next image
                total_BW = total_BW | createMask(h_poly);
                imwrite(total_BW, fullfile(currentFolder, 'Depth_Mask.png'));
                fprintf("Depth_Mask.png is saved to %s\n", currentFolder);
                satisfied = true;
                close(fig); % Close the window after finishing this folder
                
            elseif strcmp(key, 'a')
                % Key 'a': Append current polygon and prepare to draw another
                total_BW = total_BW | createMask(h_poly);
                
                % Lock the current polygon and change its color to indicate it is saved
                h_poly.Color = 'g';
                h_poly.InteractionsAllowed = 'none';
                
            elseif strcmp(key, 'r')
                % Key 'r': Restart masking for the current image
                total_BW = false(img_h, img_w);
                
                % Delete all polygon objects in the current axes
                polys = findobj(ax, 'Type', 'images.roi.Polygon');
                delete(polys);
            end
        end
    end
    
    % Get subfolders (excluding '.' and '..')
    subfolders = contents([contents.isdir]);
    subfolders = subfolders(~ismember({subfolders.name}, {'.', '..'}));
    
    % Process each subfolder recursively, passing the overwrite flag
    for k = 1:length(subfolders)
        subfolderPath = fullfile(currentFolder, subfolders(k).name);
        traverseFolder(subfolderPath, overwrite);
    end
end

function keyPressHandler(fig, evnt)
    % Listen for specific keys to control the masking flow
    if ismember(evnt.Key, {'n', 'a', 'r'})
        set(fig, 'UserData', evnt.Key);
        uiresume(fig); % Unblock the uiwait in the main loop
    end
end

function zoomScroll(fig, evnt, ax, img_w, img_h)
    %%% Custom zoom function to handle Ctrl + Scroll within image boundaries
    modifiers = get(fig, 'CurrentModifier');
    
    % Only trigger zoom if Ctrl is pressed
    if ismember('control', modifiers)
        % Get current axes limits
        xlim = get(ax, 'XLim');
        ylim = get(ax, 'YLim');
        
        % Get current mouse point relative to axes
        cp = get(ax, 'CurrentPoint');
        x = cp(1,1); 
        y = cp(1,2);
        
        % Define zoom speed factor
        factor = 1.15; 
        
        if evnt.VerticalScrollCount > 0
            % Zoom out
            xlim = x + (xlim - x) * factor;
            ylim = y + (ylim - y) * factor;
        elseif evnt.VerticalScrollCount < 0
            % Zoom in
            xlim = x + (xlim - x) / factor;
            ylim = y + (ylim - y) / factor;
        end
        
        % Restrict bounds so it doesn't zoom out past the original image size
        xlim(1) = max(xlim(1), 0.5);
        xlim(2) = min(xlim(2), img_w + 0.5);
        ylim(1) = max(ylim(1), 0.5);
        ylim(2) = min(ylim(2), img_h + 0.5);
        
        % Apply new limits if valid
        if xlim(2) > xlim(1) && ylim(2) > ylim(1)
            set(ax, 'XLim', xlim, 'YLim', ylim);
            
            %%% FIX: Limit the update rate to prevent queue flooding and black screens
            drawnow limitrate; 
        end
    end
end