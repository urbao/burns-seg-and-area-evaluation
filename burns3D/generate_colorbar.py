import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Create output folder if it doesn't exist
output_dir = "colorbar_outputs"
os.makedirs(output_dir, exist_ok=True)

# Configuration
tick_fp_digits = 2

vmin = 0.16
vmax = 0.31
n_pieces = 4
cmap_name = 'magma_r'

# Font sizes
tick_font_size = 58
label_font_size = 28

# label_title = 'Depth (m)'
# label_title = 'Confidence (Normalized)'
# label_title = 'Absolute Rel. Error (%)'
label_title = ""
# Generate boundary values
bounds = np.linspace(vmin, vmax, n_pieces + 1)

# Colors extraction
cmap_base = plt.get_cmap(cmap_name)
colors = cmap_base(np.linspace(0, 1, n_pieces))
cmap_discrete = mcolors.ListedColormap(colors)
norm_discrete = mcolors.BoundaryNorm(bounds, cmap_discrete.N)

# Configure Matplotlib to use Times New Roman
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 1.0


# Function to save a horizontal discrete colorbar
def save_horizontal_discrete():
    fig, ax = plt.subplots(figsize=(10, 2.2), dpi=300)
    fig.patch.set_facecolor('white')
    
    cb = fig.colorbar(
        plt.cm.ScalarMappable(cmap=cmap_discrete, norm=norm_discrete),
        cax=ax,
        orientation='horizontal',
        ticks=bounds,
        spacing='proportional'
    )
    
    # Format ticks to 2 decimal places, without any units
    tick_labels = [f"{x:.{tick_fp_digits}f}" for x in bounds]
    
    cb.set_ticklabels(tick_labels)
    cb.ax.tick_params(labelsize=tick_font_size, colors='#111111', length=8, width=1.5)
    
    # Update tick labels font family directly to ensure Times New Roman
    for label in cb.ax.get_xticklabels():
        label.set_fontname('Times New Roman')
        
    cb.set_label(label_title, fontsize=label_font_size, fontweight='bold', labelpad=12, color='#111111', fontname='Times New Roman')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "colorbar_discrete_horizontal.png")
    plt.savefig(output_path, bbox_inches='tight', transparent=False, facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")

# Function to save a vertical discrete colorbar
def save_vertical_discrete():
    fig, ax = plt.subplots(figsize=(2.5, 8), dpi=300)
    fig.patch.set_facecolor('white')
    
    cb = fig.colorbar(
        plt.cm.ScalarMappable(cmap=cmap_discrete, norm=norm_discrete),
        cax=ax,
        orientation='vertical',
        ticks=bounds,
        spacing='proportional'
    )
    
    tick_labels = [f"{x:.{tick_fp_digits}f}" for x in bounds]
    
    cb.set_ticklabels(tick_labels)
    cb.ax.tick_params(labelsize=tick_font_size, colors='#111111', length=8, width=1.5)
    
    for label in cb.ax.get_yticklabels():
        label.set_fontname('Times New Roman')
        
    cb.set_label(label_title, fontsize=label_font_size, fontweight='bold', labelpad=16, color='#111111', fontname='Times New Roman')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "colorbar_discrete_vertical.png")
    plt.savefig(output_path, bbox_inches='tight', transparent=False, facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")

# Function to save a horizontal continuous colorbar
def save_horizontal_continuous():
    fig, ax = plt.subplots(figsize=(10, 2.2), dpi=300)
    fig.patch.set_facecolor('white')
    
    norm_continuous = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cb = fig.colorbar(
        plt.cm.ScalarMappable(cmap=cmap_base, norm=norm_continuous),
        cax=ax,
        orientation='horizontal',
        ticks=bounds
    )
    
    tick_labels = [f"{x:.{tick_fp_digits}f}" for x in bounds]
    
    cb.set_ticklabels(tick_labels)
    cb.ax.tick_params(labelsize=tick_font_size, colors='#111111', length=8, width=1.5)
    
    for label in cb.ax.get_xticklabels():
        label.set_fontname('Times New Roman')
        
    cb.set_label(label_title, fontsize=label_font_size, fontweight='bold', labelpad=12, color='#111111', fontname='Times New Roman')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "colorbar_continuous_horizontal.png")
    plt.savefig(output_path, bbox_inches='tight', transparent=False, facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")

# Function to save a vertical continuous colorbar
def save_vertical_continuous():
    fig, ax = plt.subplots(figsize=(2.5, 8), dpi=300)
    fig.patch.set_facecolor('white')
    
    norm_continuous = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cb = fig.colorbar(
        plt.cm.ScalarMappable(cmap=cmap_base, norm=norm_continuous),
        cax=ax,
        orientation='vertical',
        ticks=bounds
    )
    
    tick_labels = [f"{x:.{tick_fp_digits}f}" for x in bounds]
    
    cb.set_ticklabels(tick_labels)
    cb.ax.tick_params(labelsize=tick_font_size, colors='#111111', length=8, width=1.5)
    
    for label in cb.ax.get_yticklabels():
        label.set_fontname('Times New Roman')
        
    cb.set_label(label_title, fontsize=label_font_size, fontweight='bold', labelpad=18, color='#111111', fontname='Times New Roman')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "colorbar_continuous_vertical.png")
    plt.savefig(output_path, bbox_inches='tight', transparent=False, facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")

if __name__ == "__main__":
    save_horizontal_discrete()
    save_vertical_discrete()
    save_horizontal_continuous()
    save_vertical_continuous()
    print("\nAll colorbars with larger font sizes generated successfully inside 'colorbar_outputs'!")
