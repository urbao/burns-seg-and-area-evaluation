%{
- Function: Reading the Env images, and allow user
to select the polygon mask for burn wound

- Input: Env images
- Output: binary mask of burn wound section
%}

clc;
clear;
close all;

%%% set root path
root_path = './data/10x10_square/20251215_165402';

%%% this code will traverse the whole sub-folders under the root_path, 
%%% if there're files called Env.png, stop and let user select the mask
traverseFolder(root_path);

function traverseFolder(currentFolder)
    %%% this function will traverse the current folder and its sub-folders
    contents = dir(currentFolder);
    required_files = {'color.png', 'depth.png'};

    % check if the multispectral_mask.png already existed
    if ismember('mask.png', {contents.name})
        fprintf("mask is existed in %s\n", currentFolder);
    % Check if Hb.png/HbO2.png/Hydration.png/StO2.png/Mask.png are all existed in the current folder
    elseif all(ismember(required_files, {contents.name}))
        % create filePath for different wavelength images
        envfilePath = fullfile(currentFolder, 'color.png');        

        % read the images
        EnvImg = imread(envfilePath);

        %%% Create figure for manual ROI
            figure
            set(gcf, 'WindowState', 'maximized');
            sgtitle(currentFolder, 'Interpreter', 'none'); % Add a title to the figure

            %%% perform roipoly
            satisfied = false;
            while ~satisfied
                white_img_ROI = [];
                %%% multiplied by 5: increase the visibility of burn wound
                subplot(1,2,1),image(EnvImg),axis on; title('Color'); axis image;
                BW=roipoly; % create a binary mask

                %%% Calculate and show white ROI
                for p=1:3 % 3 layers
                    white_img_ROI(:,:,p)=EnvImg(:,:,p).*uint8(BW); 
                end
                subplot(1,2,2),image(white_img_ROI),axis on; title('Color ROI'); axis image;                
                impixelinfo;
                                
                % ask if the user is satisfied with the mask result
                answer = questdlg('Are you satisfied with the selection?', ...
                                  'ROI Selection', ...
                                  'Yes', 'No', 'Yes');
                if strcmp(answer, 'Yes')
                    satisfied = true;
                    close all; % close the window if its mask is done
                end
            end
            
            %%% Output mask image
            imwrite(BW, fullfile(currentFolder, 'mask.png'));
            fprintf("mask is saved to %s\n", currentFolder);
    end
    
    % Get subfolders (excluding '.' and '..')
    subfolders = contents([contents.isdir]);
    subfolders = subfolders(~ismember({subfolders.name}, {'.', '..'}));
    
    % Process each subfolder recursively
    for k = 1:length(subfolders)
        subfolderPath = fullfile(currentFolder, subfolders(k).name);
        traverseFolder(subfolderPath);
    end
end