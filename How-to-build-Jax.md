First of all thanks to https://forums.developer.nvidia.com/t/jax-on-jetson-nano/182593/9?u=k34lk868 for providing a basis.

The recommended step before starting this would be reinstalling the operating system on an SSD installed in the available M2 slot. This will drastically improve the performance when it comes to the next steps.

Make sure that the Jetson is in its highest power mode and has its clocks turned on. This can be easily done from jtop (`sudo pip3 install -U jetson-stats`).

![image](https://github.com/0Unkn0wn/JetsonOrinNano-Jax-ROS2/assets/37101806/aa37363e-5605-467d-8257-c8c02f97ddd5)


Now we need to increase the swap file size. Depending on how big the installed SSD is the value can be changed. What worked for me was increasing it to 30G. It may sound like a lot but anything lower made it crash.

To increase the swap we first remove the existing one:
```
sudo swapoff -v /swapfile
```
```
sudo rm /swapfile
```
Allocate a new one:
```
sudo fallocate -l 30G /swapfile
```
Adjust read/write preferences:
```
sudo chmod 600 /swapfile
```
Make the swap portion and activate it:
```
sudo mkswap /swapfile
```
```
sudo swapon /swapfile
```
And finally, to make sure these changes are permanent we need to edit the `/etc/fstab` file:
```
sudo nano /etc/fstab
```
And make sure this line is at the end of it:
```
/swapfile swap swap defaults 0 0
```
To verify run `sudo swapon --show`

Credits for this part go to: https://linuxize.com/post/how-to-add-swap-space-on-ubuntu-18-04/

To build Jax we need to check if the paths for `cuda` and `LD_LIBRARY_PATH` are both set. These lines should be in the `.bashrc` file:
```
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}
```
And resource the file with `. ~/.bashrc` or with `source ~/.bashrc`.

The final step in the setup phase is to create a Python 3.9/3.10 virtualenv
```
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt-get update
sudo apt-get install -y python3.9 python3.9-dev python3-pip python3.9-distutils
sudo pip3 install virtualenv
sudo virtualenv -p /usr/bin/python3.9 py39
```

This will create a virtualenv in the current location so make sure the terminal is set in the right location.

To activate it run `. py39/bin/activate` or 'source py39/bin/activate'

Then run `pip install numpy scipy six wheel` to install jax dependencies and build dependencies.

Now to start building it. First, clone the repository:
```
git clone https://github.com/google/jax.git
cd jax
```
Now to compile
```
python3 build/build.py --enable_cuda --cuda_compute_capabilities=sm_87 --cuda_version=12.4 --cudnn_version=8.9.4 --target_cpu=aarch64
```
Both the cuda compute capabilities and the cuda version can be found by using jtop.
![image](https://github.com/0Unkn0wn/JetsonOrinNano-Jax-ROS2/assets/37101806/ec3defaf-5255-4eea-a15c-70c0513522ab)

In jtop cuda compute capabilities are referred to as Cuda Arch BIN.

Once it compiles we have to install the generated jaxlib wheel file:
```
pip3 install dist/*.whl
```

Now to get jax installed:
```
pip3 install -e .
```

The compilation process on an SSD will take around 3/4 hours so be patient if anything happens clear the bazel cache `sudo rm -rf /home/username/.cache/bazel` and start the compilation again.

