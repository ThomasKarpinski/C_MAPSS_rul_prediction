import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle
import copy

N_SENSORS = 17 
N_TIME = 15
KERNEL_SIZE = 3
OUT_CHANNELS = 32 
OUTPUT_FILE = 'cnn_matrix_build.gif'

N_OUTPUT_ROWS = N_TIME - KERNEL_SIZE + 1


input_data = np.random.rand(N_TIME, N_SENSORS)
output_data_final = np.random.rand(N_OUTPUT_ROWS, OUT_CHANNELS)

fig, (ax_in, ax_out) = plt.subplots(2, 1, figsize=(10, 10), gridspec_kw={'height_ratios': [1, 1.2]})
plt.subplots_adjust(hspace=0.3)

ax_in.set_title(f"INPUT: Raw Sensor Data\nWindow: {N_TIME} steps x {N_SENSORS} sensors", fontsize=12, fontweight='bold')
ax_in.imshow(input_data, cmap='Greys', aspect='auto', vmin=0, vmax=1.5)
ax_in.set_ylabel("Time Steps (t)", fontsize=10)
ax_in.set_xlabel("Input Features (Sensors)", fontsize=10)

ax_in.set_xticks(np.arange(-.5, N_SENSORS, 1), minor=True)
ax_in.set_yticks(np.arange(-.5, N_TIME, 1), minor=True)
ax_in.grid(which='minor', color='black', linestyle='-', linewidth=0.5, alpha=0.3)
ax_in.tick_params(which='both', bottom=False, left=False, labelbottom=False, labelleft=True)

rect_kernel = Rectangle((-0.5, -0.5), N_SENSORS, KERNEL_SIZE, 
                        linewidth=3, edgecolor='#FF0000', facecolor='none', zorder=10)
ax_in.add_patch(rect_kernel)


ax_out.set_title(f"OUTPUT: Feature Maps (Convolved)\nSize: {N_OUTPUT_ROWS} steps x {OUT_CHANNELS} filters", fontsize=12, fontweight='bold')
ax_out.set_ylabel("Time Steps (t')", fontsize=10)
ax_out.set_xlabel("Output Channels (Learned Features)", fontsize=10)

current_output_display = np.full((N_OUTPUT_ROWS, OUT_CHANNELS), np.nan)

cmap = copy.copy(plt.get_cmap('viridis'))
cmap.set_bad(color='white')

im_out = ax_out.imshow(current_output_display, cmap=cmap, aspect='auto', vmin=0, vmax=1)

ax_out.set_xticks(np.arange(-.5, OUT_CHANNELS, 1), minor=True)
ax_out.set_yticks(np.arange(-.5, N_OUTPUT_ROWS, 1), minor=True)
ax_out.grid(which='minor', color='black', linestyle='-', linewidth=0.3, alpha=0.2)

rect_output_row = Rectangle((-0.5, -0.5), OUT_CHANNELS, 1, 
                            linewidth=2, edgecolor='#FF0000', facecolor='none', alpha=0.0)
ax_out.add_patch(rect_output_row)


def init():
    rect_kernel.set_xy((-0.5, -0.5))
    rect_output_row.set_alpha(0.0)
    im_out.set_data(np.full((N_OUTPUT_ROWS, OUT_CHANNELS), np.nan))
    return rect_kernel, im_out, rect_output_row

def animate(i):
    new_y_in = i - 0.5
    rect_kernel.set_xy((-0.5, new_y_in))

    current_output_display[i, :] = output_data_final[i, :]
    im_out.set_data(current_output_display)
    
    new_y_out = i - 0.5
    rect_output_row.set_xy((-0.5, new_y_out))
    rect_output_row.set_alpha(1.0)
    
    return rect_kernel, im_out, rect_output_row

ani = animation.FuncAnimation(fig, animate, init_func=init, 
                              frames=N_OUTPUT_ROWS, interval=600, blit=False)

print(f"Generating animation {OUTPUT_FILE}...")
try:
    ani.save(OUTPUT_FILE, writer='pillow', fps=2)
    print("Done!")
except Exception as e:
    print(f"Error saving: {e}")
    plt.show()