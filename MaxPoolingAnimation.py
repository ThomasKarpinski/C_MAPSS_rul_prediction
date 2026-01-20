import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle
import copy

N_FEATURES = 10
N_TIME_IN = 14
KERNEL_SIZE = 2
STRIDE = 2
OUTPUT_FILE = 'max_pooling_demo.gif'


N_TIME_OUT = int((N_TIME_IN - KERNEL_SIZE) / STRIDE) + 1

input_data = np.random.randint(1, 9, size=(N_TIME_IN, N_FEATURES)).astype(float)

output_data_final = np.zeros((N_TIME_OUT, N_FEATURES))
for i in range(N_TIME_OUT):
    start_row = i * STRIDE
    end_row = start_row + KERNEL_SIZE
    output_data_final[i, :] = np.max(input_data[start_row:end_row, :], axis=0)

fig, (ax_in, ax_out) = plt.subplots(2, 1, figsize=(8, 10), gridspec_kw={'height_ratios': [2, 1]})
plt.subplots_adjust(hspace=0.3)

ax_in.set_title(f"INPUT: Feature Maps (from Conv Layer)\nSize: {N_TIME_IN} steps x {N_FEATURES} features", fontsize=12, fontweight='bold')
ax_in.imshow(input_data, cmap='Blues', aspect='auto', vmin=0, vmax=10)
ax_in.set_ylabel("Time Steps (t)", fontsize=10)
ax_in.set_xlabel("Channels / Features", fontsize=10)

ax_in.set_xticks(np.arange(-.5, N_FEATURES, 1), minor=True)
ax_in.set_yticks(np.arange(-.5, N_TIME_IN, 1), minor=True)
ax_in.grid(which='minor', color='black', linestyle='-', linewidth=0.5, alpha=0.3)
ax_in.tick_params(which='both', bottom=False, left=False, labelbottom=False, labelleft=True)

for y in range(N_TIME_IN):
    for x in range(N_FEATURES):
        val = int(input_data[y, x])
        ax_in.text(x, y, str(val), ha='center', va='center', fontsize=8, color='black', alpha=0.5)

rect_kernel = Rectangle((-0.5, -0.5), N_FEATURES, KERNEL_SIZE, 
                        linewidth=3, edgecolor='#0044FF', facecolor='none', zorder=10)
ax_in.add_patch(rect_kernel)


ax_out.set_title(f"OUTPUT: Max Pooled Data (Stride={STRIDE})\nSize: {N_TIME_OUT} steps (Halved!)", fontsize=12, fontweight='bold')
ax_out.set_ylabel("Time Steps (t')", fontsize=10)
ax_out.set_xlabel("Channels / Features", fontsize=10)

current_output_display = np.full((N_TIME_OUT, N_FEATURES), np.nan)
cmap_out = copy.copy(plt.get_cmap('Oranges'))
cmap_out.set_bad(color='white')

im_out = ax_out.imshow(current_output_display, cmap=cmap_out, aspect='auto', vmin=0, vmax=10)

ax_out.set_xticks(np.arange(-.5, N_FEATURES, 1), minor=True)
ax_out.set_yticks(np.arange(-.5, N_TIME_OUT, 1), minor=True)
ax_out.grid(which='minor', color='black', linestyle='-', linewidth=0.3, alpha=0.2)

rect_output_row = Rectangle((-0.5, -0.5), N_FEATURES, 1, 
                            linewidth=2, edgecolor='#0044FF', facecolor='none', alpha=0.0)
ax_out.add_patch(rect_output_row)

text_objects = []
for y in range(N_TIME_OUT):
    row_texts = []
    for x in range(N_FEATURES):
        t = ax_out.text(x, y, "", ha='center', va='center', fontsize=9, fontweight='bold', color='black')
        row_texts.append(t)
    text_objects.append(row_texts)


def init():
    rect_kernel.set_xy((-0.5, -0.5))
    rect_output_row.set_alpha(0.0)
    im_out.set_data(np.full((N_TIME_OUT, N_FEATURES), np.nan))
    for row in text_objects:
        for t in row:
            t.set_text("")
    return rect_kernel, im_out, rect_output_row

def animate(i):
    input_y_pos = i * STRIDE - 0.5
    rect_kernel.set_xy((-0.5, input_y_pos))
    
    current_output_display[i, :] = output_data_final[i, :]
    im_out.set_data(current_output_display)
    
    for x in range(N_FEATURES):
        val = int(output_data_final[i, x])
        text_objects[i][x].set_text(str(val))
    
    output_y_pos = i - 0.5
    rect_output_row.set_xy((-0.5, output_y_pos))
    rect_output_row.set_alpha(1.0)
    
    return rect_kernel, im_out, rect_output_row, *[t for row in text_objects for t in row]

ani = animation.FuncAnimation(fig, animate, init_func=init, 
                              frames=N_TIME_OUT, interval=1000, blit=False)

print(f"Generating  {OUTPUT_FILE}...")
try:
    ani.save(OUTPUT_FILE, writer='pillow', fps=1.5)
    print("Done!")
except Exception as e:
    print(f"Error: {e}")
    plt.show()