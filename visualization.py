import imageio
import os
import glob

def create_animation(image_folder, animation_path, fps=2):
    """
    Creates a GIF animation from a folder of images.

    Args:
        image_folder (str): The folder containing the images.
        animation_path (str): The path to save the animation file.
        fps (int, optional): The frames per second for the animation. Defaults to 2.
    """
    try:
        import imageio
    except ImportError:
        print("imageio library not found. Please install it using 'pip install imageio'")
        return

    images = []
    # Get a sorted list of image files
    for filename in sorted(glob.glob(os.path.join(image_folder, '*.png'))):
        images.append(imageio.imread(filename))

    if not images:
        print(f"No images found in {image_folder}")
        return

    # Create the animation
    imageio.mimsave(animation_path, images, fps=fps)
    print(f"Animation saved to {animation_path}")

if __name__ == '__main__':
    # Example usage:
    create_animation('epoch_predictions', 'training_animation.gif', fps=2)
