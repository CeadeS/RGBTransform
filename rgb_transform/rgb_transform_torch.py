import os
import numpy as np
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
    
import torch

with open(os.path.join(os.path.dirname(__file__),'config.toml'), 'rb') as fp:    
    __default__ = tomllib.load(fp)['constant']
    __DATA__ = torch.tensor(__default__['spectrum_mapping']['spectrum_mapping'])
    __band_info__ = __default__['bands']


def xyz_from_xy(x, y):
    """Return the vector (x, y, 1-x-y)."""
    return torch.tensor((x, y, 1-x-y))

def to_grey(im: torch.tensor):
    im = (im[:,0] * 299.0/1000 + im[:,1] * 587.0/1000 + im[:,2] * 114.0/1000)
    im = im - im.min()
    im = im/im.max()
    return im


def use_config(config_file):
    if config_file is not None:
        print(f"Read Config {config_file} parameters are controlled by config file")
        with open(config_file, 'rb') as fp:    
            constant = tomllib.load(fp)['constant']
            DATA = np.array(constant['spectrum_mapping']['spectrum_mapping'])        
            band_info = constant['bands']
        return constant, DATA, band_info
    else: 
        return __default__, __DATA__, __band_info__


#class ColourSystem(torch.jit.ScriptModule):
class ColourSystem(torch.nn.Module):
    """A class representing a colour system.

    A colour system defined by the CIE x, y and z=1-x-y coordinates of
    its three primary illuminants and its "white point".

    TODO: Implement gamma correction

    """
    @staticmethod
    def _gamma(x : torch.tensor, gamma: float, coeff_1: float=12.092, coeff_2: float=0.055, threshold: float=0.0031):
        return torch.where(x < threshold,
                           coeff_1 * x,
                           (1+coeff_2) * torch.pow(x,1/gamma) - coeff_2
                           )
    @staticmethod
    def srgb_gamma(x):
        gamma = 2.2
        coeff_1 = 4.5
        coeff_2 = 0.099
        threshold = 0.0018
        return ColourSystem._gamma(x, gamma, coeff_1, coeff_2, threshold)

    @staticmethod
    def hdtv_gamma(x):
        gamma = 2.4
        coeff_1 = 12.92
        coeff_2 = 0.055
        threshold = 0.0031
        return ColourSystem._gamma(x, gamma, coeff_1, coeff_2, threshold)

    @staticmethod
    def uhd_gamma(x):
        gamma = (torch.DoubleTensor([1]) / torch.DoubleTensor([0.45])).to(x.device)
        coeff_1 = 4.5
        beta = 0.018053968510807
        coeff_2 = 5.5 * beta
        threshold = beta
        return ColourSystem._gamma(x, gamma, coeff_1, coeff_2, threshold)
    
    @staticmethod
    def batched_dot(a: torch.Tensor, b: torch.Tensor):
        b = b.unsqueeze(-2)
        a = torch.multiply(a,b).sum(dim=-1).squeeze()
        return a
    
    @staticmethod
    def spec_dot_cmf(spec: torch.Tensor, cmf: torch.Tensor):
        spec = spec.unsqueeze(-1) # add batch dimension to constant 1d vector
        cmf = cmf.unsqueeze(0)
        return torch.multiply(spec,cmf).sum(dim=1).squeeze()    
    
    
    # The CIE colour matching function for 380 - 780 nm in 5 nm interval
    def __init__(self, red, green, blue, white, gamma_correction = None, eps=1e-9, increase_contrast=__default__['default_opts']['increase_contrast'], config_file=None):        
        """Initialise the ColourSystem object.

        Pass vectors (ie NumPy arrays of shape (3,)) for each of the
        red, green, blue  chromaticities and the white illuminant
        defining the colour system.

        """
        super(ColourSystem,self).__init__()
        constant, DATA, band_info = use_config(config_file)
        if config_file is not None:
            increase_contrast=constant['default_opts']['increase_contrast']
        
        print(f"Increase Contrast set to {increase_contrast}")   

        # Chromaticities
        self.red, self.green, self.blue = red, green, blue
        self.white = white
        # The chromaticity matrix (rgb -> xyz) and its inverse
        self.M = torch.vstack((self.red, self.green, self.blue)).to(torch.double).T ### important T
        self.MI = torch.linalg.inv(self.M)
        # White scaling array
        self.wscale = self.MI.mul(self.white.unsqueeze(0)).sum(-1)
        self.cmf = torch.nn.Parameter(torch.tensor(DATA))
        if gamma_correction==None:
            self.gamma_correction = torch.nn.Identity()
        else:
            self.gamma_correction = gamma_correction
        # xyz -> rgb transformation matrix
        self.T = torch.nn.Parameter(self.MI / self.wscale.unsqueeze(-1))
        self.increase_contrast = increase_contrast

    def xyz_to_rgb(self, xyz, out_fmt=None):
        """Transform from xyz to rgb representation of colour.

        The output rgb components are normalized on their maximum
        value. If xyz is out the rgb gamut, it is desaturated until it
        comes into gamut.

        By default, fractional rgb components are returned; if
        out_fmt='html', the HTML hex string '#rrggbb' is returned.

        """
        rgb = ColourSystem.batched_dot(self.T, xyz) # rgb = self.T.dot(xyz)
        rgb = torch.where(torch.le(rgb.min(axis=-1, keepdims=True).values,0), rgb - rgb.min(axis=-1, keepdims=True).values, rgb)
        #rgb = torch.divide(rgb,rgb.max(axis=-1, keepdims=1),out=rgb, where=~torch.all(np.equal(rgb, 0.), axis=-1, keepdims=True))
        _rgb = torch.divide(rgb,rgb.max(dim=-1, keepdim=True).values)
        rgb = torch.where(torch.all(torch.eq(rgb, 0.), axis=-1, keepdim=True), rgb,_rgb)
        rgb = self.gamma_correction(rgb)
        if out_fmt == 'html':
            return self.rgb_to_hex(rgb)
        return rgb

    def rgb_to_hex(self, rgb):
        """Convert from fractional rgb values to HTML-style hex string."""

        hex_rgb = (255 * rgb).int()
        return '#{:02x}{:02x}{:02x}'.format(*hex_rgb)

    def spec_to_xyz(self, spec):
        """Convert a spectrum to an xyz point.

        The spectrum must be on the same grid of points as the colour-matching
        function, self.cmf: 380-780 nm in 5 nm steps.

        """
        #print("calles spec to xyz: ",spec.shape, self.cmf.shape)
        #(6960, 81) (81, 3)
        #(6960, 3)
        #torch.Size([6960, 81]) torch.Size([81, 3])
        #torch.Size([6960, 3])
        #XYZ = spec.dot(self.cmf).squeeze() # #XYZ = np.sum(spec[:, np.newaxis] * self.cmf, axis=0)        
        XYZ = ColourSystem.spec_dot_cmf(spec,self.cmf) # #XYZ = np.sum(spec[:, np.newaxis] * self.cmf, axis=0)      
        if False:
            den = torch.sum(XYZ, axis=-1, keepdims=True)

            _XYZ = torch.divide(XYZ,den, out=XYZ)
            XYZ = torch.where(torch.greater(den, 1), _XYZ, XYZ)
        return XYZ# / den

    def spec_to_rgb(self, spec, out_fmt=None):
        """Convert a spectrum to an rgb value."""
        xyz = self.spec_to_xyz(spec)
        return self.xyz_to_rgb(xyz, out_fmt)

    def forward(self,x):
        assert x.ndim==2
        rgb = self.spec_to_rgb(x)
        if self.increase_contrast:
            rgb = rgb * x.mean(axis=1, keepdims=True)
            rgb = rgb / rgb.max()
        return rgb


        return spectrum

#class RGBTransform(torch.jit.ScriptModule):
class RGBTransform(torch.nn.Module):

    def __init__(self, cs =__default__['default_opts']['color_system'], merge_spectral_images = __default__['default_opts']['merge_spectral_images'], to_grey = __default__['default_opts']['convert_to_greyscale'], cams=__default__['default_opts']['n_cams'], config_file=None):
        super(RGBTransform, self).__init__()
        constant, DATA, band_info = use_config(config_file)
        
        if config_file is not None:
            cs = constant['default_opts']['color_system']
            merge_spectral_images = constant['default_opts']['merge_spectral_images'] 
            to_grey = constant['default_opts']['convert_to_greyscale']
            cams = constant['default_opts']['n_cams']

        if cs == 'uhd':
            self.cs = ColourSystem(red=xyz_from_xy(0.708, 0.292),
                                   green=xyz_from_xy(0.170, 0.797),
                                   blue=xyz_from_xy(0.131, 0.046),
                                   gamma_correction = ColourSystem.uhd_gamma,
                                   white=xyz_from_xy(0.3127, 0.3291)) # D65_illuminant
        else:
            assert isinstance(cs, ColourSystem) or isinstance(cs,torch.jit._trace.TopLevelTracedModule)
            self.cs = cs

        self.lam = torch.arange(380., 781., 5)
        self.cams = cams
        self.band_wavelengths_idxs_2 = None
        if self.cams==2:
            self.bands_1 = torch.as_tensor(band_info['2_cams']['bands']['2_cams_2_bands_band_1'])
            self.bands_2 = torch.as_tensor(band_info['2_cams']['bands']['2_cams_2_bands_band_2'])
            
            self.brightfiled_channel_1  = torch.as_tensor(band_info['2_cams']['bands']['2_cams_brightfield_index_1'])
            self.brightfiled_channel_2  = torch.as_tensor(band_info['2_cams']['bands']['2_cams_brightfield_index_2'])
            
            self.bands_indices_1 = torch.as_tensor(band_info['2_cams']['bands']['2_cams_2_bands_indices_1'])
            self.bands_indices_2 = torch.as_tensor(band_info['2_cams']['bands']['2_cams_2_bands_indices_2'])
            
            self.band_wavelengths_idxs_1 = [((torch.arange((band_begin/5)*5, band_end,5)-380)/5).long() for band_begin, band_end in self.bands_1]
            self.band_wavelengths_idxs_2 = [((torch.arange((band_begin/5)*5, band_end,5)-380)/5).long()  for band_begin, band_end in self.bands_2]

            self.band_filt_1 = self.get_conv_filters(self.band_wavelengths_idxs_1)
            
            
            if min([self.bands_1.min().item(),self.bands_2.min().item()]) < 435:
                raise ValueError
            if max([self.bands_1.max().item(),self.bands_2.max().item()]) > 780:
                raise ValueError
        elif self.cams==1:
            self.bands_1 = torch.as_tensor(band_info['1_cams']['bands']['1_cams_1_bands_band_1'])
            self.bands_indices_1 = torch.as_tensor(band_info['2_cams']['bands']['2_cams_2_bands_indices_1'])
            self.brightfiled_channel_1  = torch.as_tensor(band_info['1_cams']['bands']['1_cams_brightfield_index_1'])
            self.band_wavelengths_idxs_1 = [((torch.arange((band_begin/5)*5, band_end,5)-380)/5).long() for band_begin, band_end in self.bands_1]
            self.band_filt_1 = self.get_conv_filters(self.band_wavelengths_idxs_1)
            self.brightfiled_channel_2 = None
            if self.bands_1.min().item() < 495:
                raise ValueError
            if self.bands_1.max().item() > 780:
                raise ValueError
        else:
            raise NotImplementedError
            
        
        
        self.merge_spectral_images = merge_spectral_images
        self.to_grey = to_grey
        
        for param in self.parameters():
            param.requires_grad = False



    def get_conv_filters(self, band_wavelengths_idxs):
        filt = torch.nn.Conv2d(len(band_wavelengths_idxs),81,1,1,bias=False)
        filt.weight.data *=0
        for i,b in enumerate(band_wavelengths_idxs):
            filt.weight.data[b,i,:,:] = 1/len(b)
        return filt

    def spect_image_to_rgbs(self, multi_spec_image):
        shape = multi_spec_image.shape

        spectral_images = []
            
        
        im = multi_spec_image[:,self.bands_indices_1,:,:]
        #print(im)
        spectral_images.append(self.extract_spectrum(self.band_wavelengths_idxs_1, im))
        
        if self.cams==2:
            im = multi_spec_image[:,self.bands_indices_2,:,:]
            if self.merge_spectral_images:
                spectral_images[0] = spectral_images[0] + self.extract_spectrum(self.band_wavelengths_idxs_2,im) / 2
            else:
                spectral_images.append(self.extract_spectrum(self.band_wavelengths_idxs_2,im))
            #print("spect shape:", spectral_images[-1].shape)
            

            
        
        rgb_images = []
        #1, 81, 58, 120)
        for im in spectral_images:
            im = torch.movedim(im, -3,-1)
            im = im.view(-1, im.shape[-1])
            rgb_im = self.cs(im)
            rgb_im = rgb_im.view(shape[0],shape[-2],shape[-1],3)
            rgb_im = torch.movedim(rgb_im, -1,1)            
            rgb_images.append(rgb_im)
            
        
        if not self.to_grey: return rgb_images
        return list(to_grey(a) for a in rgb_images)
        

    def forward(self, x):
        with torch.no_grad():
            ### rgb image ... channels, width, heights - to pixel stack
            squeeze=False
            if x.ndim==3:
                x = x[np.newaxis,:,:,:]
                squeeze=True
            elif x.ndim!=4:
                raise NotImplementedError

            x = self.spect_image_to_rgbs(x)

            if squeeze: x = list(xx.squeeze() for xx in x )
            return x


    def extract_spectrum(self, band_wavelengths_idxs, multi_band_image_stack):
        if multi_band_image_stack.ndim==3:
            multi_band_image_stack = multi_band_image_stack.unsqueeze(0)

        spectrum = torch.zeros([multi_band_image_stack.size(0),*self.lam.shape,*multi_band_image_stack[0,0].shape],).double()
        for im_idx, multi_band_image in enumerate(multi_band_image_stack):
            for band_wanvelengths_idx,single_band_image in zip(band_wavelengths_idxs, multi_band_image):
                value = single_band_image.double() / len(band_wanvelengths_idx)
                spectrum[im_idx,band_wanvelengths_idx]=torch.add(spectrum[im_idx,band_wanvelengths_idx],value.unsqueeze(0))
        return spectrum



illuminant_D65 = xyz_from_xy(0.3127, 0.3291)
cs_hdtv = ColourSystem(red=xyz_from_xy(0.67, 0.33),
                       green=xyz_from_xy(0.21, 0.71),
                       blue=xyz_from_xy(0.15, 0.06),
                       gamma_correction = ColourSystem.hdtv_gamma,
                       white=illuminant_D65)

cs_smpte = ColourSystem(red=xyz_from_xy(0.63, 0.34),
                        green=xyz_from_xy(0.31, 0.595),
                        blue=xyz_from_xy(0.155, 0.070),
                        white=illuminant_D65)

cs_srgb = ColourSystem(red=xyz_from_xy(0.64, 0.33),
                       green=xyz_from_xy(0.30, 0.60),
                       blue=xyz_from_xy(0.15, 0.06),
                       gamma_correction = ColourSystem.srgb_gamma,
                       white=illuminant_D65)

cs_uhd = ColourSystem(red=xyz_from_xy(0.708, 0.292),
                      green=xyz_from_xy(0.170, 0.797),
                      blue=xyz_from_xy(0.131, 0.046),
                      gamma_correction = ColourSystem.uhd_gamma,
                      white=illuminant_D65)


class PreprocessingPipeline(torch.nn.Module):
    def __init__(self,cs, mult_brightfield=False, brightfield_weight=0.08642071155873016, apply_mask=True, to_grey=False, merge_spectral_images=False, cams=2, config_file=None, substract_background=True, return_original_channels=False, channel_dim=0):
        super(PreprocessingPipeline,self).__init__()
        self.extr =  RGBTransform(cs=cs,merge_spectral_images=merge_spectral_images, to_grey=to_grey, cams=cams, config_file=config_file).double() ### TODO merge must be set to true IMPORTANT!!!!!
        #print(cs, mult_brightfield, brightfield_weight, mask, to_grey)
        #self.extr = torch.jit.trace(self.extr, (torch.rand(12,50,60).double()))
        self.merge_spectral_images = merge_spectral_images
        self.mult_brightfield = mult_brightfield
        self.brightfield_weight = brightfield_weight
        self.to_grey = to_grey
        self.cams=cams
        self.apply_mask=apply_mask
        self.substract_background = substract_background
        self.return_original_channels = return_original_channels
        self.channel_dim = channel_dim
        #print("WARNING#### MERGE NOT USED MERGE NOT USED")

    def transform_18_to_24(self, x):
        """
        x is a PyTorch tensor with shape [18, H, W].
        We return a new tensor y with shape [24, H, W].
        
        Channel layout (1-based indexing for clarity):
          - In the output, channels 1..9 come from x[1..9],
          - channels 10..12 are zeros,
          - channels 13..21 come from x[10..18],
          - channels 22..24 are zeros.
        """
        assert x.dim() == 3, "Input must be a 3D tensor, i.e. [channels, height, width]"
        assert x.shape[0] == 18, "Expected 18 channels in the input"
        
        c, h, w = x.shape
        # Create the output tensor with 24 channels, filled with zeros
        y = torch.zeros((24, h, w), dtype=x.dtype, device=x.device)
        
        # Copy first 9 channels directly
        y[0:9] = x[0:9]  # 0-based indexing: channels 0..8
        
        # Insert zeros for channels 9..11 (no assignment needed; already zero)
        
        # Copy the next 9 channels into positions 12..20
        y[12:21] = x[9:18]  # copy old 9 channels from index 9..17
        
        # Channels 21..23 remain zero
        
        return y

    def _preprocess(self, im):
        im = torch.where(im>=65000,0,im)
        im = im.double()
        l = torch.any(torch.gt(im,4095))
        im = (im*l)/65535. + (im/4096.*(~l))
        if im.shape[self.channel_dim]==18:
            im = self.transform_18_to_24(im)
        
        if im.shape[self.channel_dim]==24:
            if self.substract_background:
                mask = im[12:]
                im[:12] = im[:12] - (im[:12] * torch.eq(im[12:], 0)).flatten(1).mean(dim=1).unsqueeze(-1).unsqueeze(-1)
            if self.apply_mask:
                im = im[:12]*~torch.eq(im[12:], 0)
        elif im.shape[self.channel_dim]==12:
            pass
        elif im.shape[self.channel_dim]==8:
            pass
        else:
            print(im.shape)
            raise NotImplementedError('Image must have 24, 12 or 8 channels')
            
        if self.return_original_channels:
            return (im*255).to(torch.uint8)
        
        brightfield_channel = self.extr.brightfiled_channel_1

        rgb_list = self.extr(im)
        if self.mult_brightfield:
            for rgb_idx in range(len(rgb_list)):
                rgb = rgb_list[rgb_idx]
                a =  1 * (1-self.brightfield_weight) + self.brightfield_weight * im[brightfield_channel,:,:]
                rgb_list[rgb_idx] = (rgb * a)# / rgb.mean()
                brightfield_channel = self.extr.brightfiled_channel_2

        return  [(ret_im*255).to(torch.uint8) for ret_im in rgb_list]
        
    def forward(self, x):
        with torch.no_grad():
            return self._preprocess(x)
        
from functools import partial
class TiffLoader(torch.nn.Module):
    def __init__(self, mult_brightfield=True, brightfield_weight=0.08642071155873016, merge_spectral_images=False, channel_dim=None, spect_number=None, to_grey=False, cams=2, config_file=None):
        super(TiffLoader,self).__init__()

        self.illuminant_D65 = xyz_from_xy(0.3127, 0.3291)
        self.cs = cs_uhd
        self.merge_spectral_images = merge_spectral_images
        self.pipeline = PreprocessingPipeline(cs=self.cs, mult_brightfield=mult_brightfield,brightfield_weight=brightfield_weight, merge_spectral_images=merge_spectral_images, to_grey=to_grey, cams=cams, config_file=config_file)
        self.channel_dim=channel_dim
        self.spect_number = spect_number
        if channel_dim==-1:
            self.transpose_fn = partial(torch.permute,dims=[2,0,1])            
        elif channel_dim==0:
            self.transpose_fn = torch.nn.Identity()
        elif channel_dim==2:
            self.transpose_fn = partial(torch.permute,dims=[2,0,1])
        elif channel_dim==None:
            pass
        else:
            raise NotImplementedError

    def forward(self, path):
        with torch.no_grad():
            im = torch.tensor(load_tiff(path), dtype=torch.double)
            im = self.pipeline(im)
            return im
        
    def __call__(self, path):
        im = load_tiff(path)
        if self.channel_dim == None: # determine channel dim aka tiff layout
            if im.shape[0] in [8,12,24]:
                self.channel_dim=2
                self.transpose_fn = torch.nn.Identity()
            elif im.shape[2] in [8,12,24]:
                self.channel_dim=0
                self.transpose_fn = partial(torch.permute,dims=[2,0,1])
            else:
                raise NotImplementedError
        

        ims = self.pipeline(self.transpose_fn(im))
        if self.spect_number is not None: return ims[self.spect_number].numpy() 
        return tuple(ret_im.numpy() for ret_im in  ims)

class TiffBytesLoader(torch.nn.Module):
    #class TiffBytesLoader(torch.jit.ScriptModule):
    def __init__(self, mult_brightfield=True, brightfield_weight=0.08642071155873016, merge_spectral_images=False):
        super(TiffBytesLoader,self).__init__()

        self.illuminant_D65 = xyz_from_xy(0.3127, 0.3291)
        self.cs = cs_uhd
        self.merge_spectral_images = merge_spectral_images
        self.pipeline = PreprocessingPipeline(cs=self.cs, mult_brightfield=mult_brightfield,brightfield_weight=brightfield_weight, merge_spectral_images=merge_spectral_images)

    def forward(self, bytesarray):
        with torch.no_grad():
            imageByte = io.BytesIO(bytearray(bytesarray))
            kf = tifff.TiffFile(imageByte).pages.keyframe
            im = torch.tensor(kf.asarray().astype(np.int64))
            
            return im



from tifffile import imread
from torch import as_tensor
def load_tiff(path):
    return as_tensor(imread(path).astype(np.int64))#.movedim(-1,0)
    
    


