import numpy as np
import os

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


with open(os.path.join(os.path.dirname(__file__),'config.toml'), 'rb') as fp:    
    __default__ = tomllib.load(fp)['constant']
    __DATA__ = np.array(__default__['spectrum_mapping']['spectrum_mapping'])
    __band_info__ = __default__['bands']

def xyz_from_xy(x, y):
    """Return the vector (x, y, 1-x-y)."""
    return np.array((x, y, 1-x-y))

def to_grey(im: np.array):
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


        
        
class ColourSystem():
    """A class representing a colour system.

    A colour system defined by the CIE x, y and z=1-x-y coordinates of
    its three primary illuminants and its "white point".

    TODO: Implement gamma correctionfprint

    """    
    @staticmethod
    def _gamma(x : np.array, gamma: float, coeff_1: float=12.092, coeff_2: float=0.055, threshold: float=0.0031):
        return np.where(x < threshold,
                           coeff_1 * x,
                           (1+coeff_2) * np.power(x,1/gamma) - coeff_2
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
        gamma = (np.double([1]) / np.double([0.45]))
        coeff_1 = 4.5
        beta = 0.018053968510807
        coeff_2 = 5.5 * beta
        threshold = beta
        return ColourSystem._gamma(x, gamma, coeff_1, coeff_2, threshold)
    
    @staticmethod
    def batched_dot(a: np.array, b: np.array):
        a = np.dot(a[np.newaxis],b.T).T.squeeze()
        return a


    
    
    
    
    
    
    
    
    # The CIE colour matching function for 380 - 780 nm in 5 nm intervals
    def __init__(self, red, green, blue, white, gamma_correction = None, increase_contrast=__default__['default_opts']['increase_contrast'], config_file=None):        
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
        self.M = np.vstack((self.red, self.green, self.blue)).T 
        self.MI = np.linalg.inv(self.M)
        # White scaling array
        self.wscale = self.MI.dot(self.white)
        self.cmf = DATA
        if gamma_correction==None:
            self.gamma_correction = lambda x:x
        else:
            self.gamma_correction = gamma_correction
        # xyz -> rgb transformation matrix
        self.T = self.MI / self.wscale[:, np.newaxis]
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
        rgb = np.where(np.less(rgb.min(axis=-1, keepdims=True),0), rgb - rgb.min(axis=-1, keepdims=True), rgb)
        rgb = np.divide(rgb,rgb.max(axis=-1, keepdims=1),out=rgb, where=~np.all(np.equal(rgb, 0.), axis=-1, keepdims=True))
        #rgb = rgb / rgb.max()
        rgb = self.gamma_correction(rgb)
        if out_fmt == 'html':
            return self.rgb_to_hex(rgb)
        return rgb

    def rgb_to_hex(self, rgb):
        """Convert from fractional rgb values to HTML-style hex string."""
        
        hex_rgb = (255 * rgb).astype(int)
        hex_rgbs = [hex_rgb] if hex_rgb.ndim==1 else hex_rgb
        return ['#{:02x}{:02x}{:02x}'.format(*_hex_rgb) for _hex_rgb in hex_rgbs]

    def spec_to_xyz(self, spec):
        """Convert a spectrum to an xyz point.

        The spectrum must be on the same grid of points as the colour-matching
        function, self.cmf: 380-780 nm in 5 nm steps.

        """
        #print(spec.shape, self.cmf.shape)
        #torch.Size([6960, 81]) torch.Size([81, 3])
        XYZ = spec.dot(self.cmf).squeeze() # #XYZ = np.sum(spec[:, np.newaxis] * self.cmf, axis=0)      
        den = np.sum(XYZ, axis=-1, keepdims=True)
        XYZ = np.divide(XYZ,den, out=XYZ, where=np.greater(den, 1))
        return XYZ# / den

    def spec_to_rgb(self, spec, out_fmt=None):
        """Convert a spectrum to an rgb value."""
        
        xyz = self.spec_to_xyz(spec)
        return self.xyz_to_rgb(xyz, out_fmt)

    def __call__(self,x: np.array): # x is in shape [batch of pixels, spectral histogram]
        assert x.ndim==2
        rgb = self.spec_to_rgb(x)
        if self.increase_contrast:
            rgb = rgb * x.mean(axis=1, keepdims=True)
            rgb = rgb / rgb.max()        
        return rgb
    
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

from functools import partial
class RGBTransform():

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
                                   white=xyz_from_xy(0.3127, 0.3291),
                                  config_file=config_file) # D65_illuminant
        else:
            #assert isinstance(cs, ColourSystem) or isinstance(cs,torch.jit._trace.TopLevelTracedModule)
            self.cs = cs

        self.lam = np.arange(380., 781., 5)
        self.cams = cams
        self.band_wavelengths_idxs_2 = None
        if self.cams==2:
            self.bands_1 = np.array(band_info['2_cams']['bands']['2_cams_2_bands_band_1'])
            self.bands_2 = np.array(band_info['2_cams']['bands']['2_cams_2_bands_band_2'])
            
            self.brightfiled_channel_1  = np.array(band_info['2_cams']['bands']['2_cams_brightfield_index_1'])
            self.brightfiled_channel_2  = np.array(band_info['2_cams']['bands']['2_cams_brightfield_index_2'])
            
            self.bands_indices_1 = np.array(band_info['2_cams']['bands']['2_cams_2_bands_indices_1'])
            self.bands_indices_2 = np.array(band_info['2_cams']['bands']['2_cams_2_bands_indices_2'])
            self.band_wavelengths_idxs_1 = [((np.arange((band_begin/5)*5, band_end,5)-380)/5).astype(np.uint8) for band_begin, band_end in self.bands_1]
            self.band_wavelengths_idxs_2 = [((np.arange((band_begin/5)*5, band_end,5)-380)/5).astype(np.uint8) for band_begin, band_end in self.bands_2]
            if np.min([self.bands_1.min(),self.bands_2.min()]) < 435:
                raise ValueError
            if np.max([self.bands_1.max(),self.bands_2.max()]) > 780:
                raise ValueError
        elif self.cams==1:
            self.bands_1 = np.array(band_info['1_cams']['bands']['1_cams_1_bands_band_1'])
            self.brightfiled_channel_1  = np.array(band_info['1_cams']['bands']['1_cams_brightfield_index_1'])
            self.band_wavelengths_idxs_1 = [((np.arange((band_begin/5)*5, band_end,5)-380)/5).astype(np.uint8) for band_begin, band_end in self.bands_1]
            if self.bands_1.min() < 495:
                raise ValueError
            if self.bands_1.max() > 780:
                raise ValueError
        else:
            raise NotImplementedError
            
        
        

        self.merge_spectral_images = merge_spectral_images
        self.to_grey = to_grey

        

    
    def spect_image_to_rgbs(self, multi_spec_image):
        shape = multi_spec_image.shape

        spectral_images = []
            
        
        im = multi_spec_image[:,self.bands_indices_1,:,:]
        #print(im)
        spectral_images.append(self.extract_spectrum(self.band_wavelengths_idxs_1, im))
        
        if self.cams==2:
            im = multi_spec_image[:,self.bands_indices_2,:,:]
            if self.merge_spectral_images:
                spectral_images[0] = spectral_images[0] + self.extract_spectrum(self.band_wavelengths_idxs_2,im)
            else:
                spectral_images.append(self.extract_spectrum(self.band_wavelengths_idxs_2,im))
            #print("spect shape:", spectral_images[-1].shape)
            

            
        
        rgb_images = []
        #1, 81, 58, 120)
        for im in spectral_images:
            im = np.moveaxis(im, -3,-1)
            im = im.reshape(-1, im.shape[-1])
            rgb_im = self.cs(im)
            rgb_im = rgb_im.reshape(shape[0],shape[-2],shape[-1],3)
            rgb_im = np.moveaxis(rgb_im, -1,1)            
            rgb_images.append(rgb_im)
            #(81, 3)
            
        
        if not self.to_grey: return rgb_images
        return list([to_grey(a) for a in rgb_images])

    def __call__(self, x):
        ### rgb image ... channels, width, heights - to pixel stack
        squeeze=False
        if x.ndim==3:
            x = x[np.newaxis,:,:,:]
            squeeze=True
        elif x.ndim!=4:
            raise NotImplementedError

        x = self.spect_image_to_rgbs(x)
        
        if squeeze: x = [xx.squeeze() for xx in x ]        
        return x

    def extract_spectrum(self, band_wavelengths_idxs_list: np.array, multi_band_image_stack: np.array):
        spectrum = np.zeros([multi_band_image_stack.shape[0],*self.lam.shape,*multi_band_image_stack[0,0].shape],).astype(np.double)
        for im_idx, multi_band_image in enumerate(multi_band_image_stack):
            for band_wanvelengths_idxs, single_band_image in zip(band_wavelengths_idxs_list, multi_band_image):                
                value = single_band_image / len(band_wanvelengths_idxs)
                spectrum[im_idx,band_wanvelengths_idxs]=np.add(spectrum[im_idx,band_wanvelengths_idxs],np.expand_dims(value,0))
        return spectrum
    
class PreprocessingPipeline():
    def __init__(self,cs, mult_brightfield=False, brightfield_weight=0.08642071155873016, apply_mask=True, to_grey=False, merge_spectral_images=False, cams=2, config_file=None, substract_background=True, return_original_channels=False):
        super(PreprocessingPipeline,self).__init__()
        self.extr =  RGBTransform(cs=cs,merge_spectral_images=merge_spectral_images, to_grey=to_grey, cams=cams, config_file=config_file) ### TODO merge must be set to true IMPORTANT!!!!!
        #print(cs, mult_brightfield, brightfield_weight, mask, to_grey)
        #self.extr = torch.jit.trace(self.extr, (torch.rand(12,50,60).double()))
        self.merge_spectral_images = merge_spectral_images
        self.mult_brightfield = mult_brightfield
        self.brightfield_weight = brightfield_weight
        self.to_grey = to_grey
        self.cams=cams
        self.apply_mask = apply_mask
        self.substract_background = substract_background
        self.return_original_channels=return_original_channels

    def _preprocess(self, im):
        im = np.where(im>=65000,0,im)
        im = im.astype(np.double)
        l = np.any(np.greater(im,4095))
        im = (im*l)/65535. + (im/4096.*(~l))
        if im.shape[0]==24:
            if self.substract_background:
                mask = im[12:]
                im[:12] = im[:12] - (im[:12] * torch.equal(im[12:], 0)).flatten(1).mean(axis=1)[:,np.newaxis, np.newaxis]
            if self.apply_mask:
                im = im[:12]*~np.equal(im[12:], 0)
        elif im.shape[0]==12:
            pass
        elif im.shape[0]==8:
            pass
        else:
            raise NotImplementedError('Image must have 24, 12 or 8 channels')
        if self.return_original_channels:
            return (im*255).astype(np.uint8)
        
        brightfield_channel = self.extr.brightfiled_channel_1
        
        rgb_list = self.extr(im)
        if self.mult_brightfield:
            for rgb_idx in range(len(rgb_list)):
                rgb = rgb_list[rgb_idx]
                a =  1 * (1-self.brightfield_weight) + self.brightfield_weight * im[brightfield_channel,:,:]
                rgb_list[rgb_idx] = (rgb * a)# / rgb.mean()
                brightfield_channel = self.extr.brightfiled_channel_2
              
        return  [(ret_im*255).astype(np.uint8) for ret_im in rgb_list]
               


    def __call__(self, x):
        return self._preprocess(x)
    


from functools import partial

def identity(arr: np.array):
    return arr
class TiffLoader():
    def __init__(self, mult_brightfield=True, brightfield_weight=0.01642071155873016, merge_spectral_images=False, channel_dim=None, spect_number=None, to_grey=False, cams=2, config_file=None):
        super(TiffLoader,self).__init__()

        self.illuminant_D65 = xyz_from_xy(0.3127, 0.3291)
        self.cs = cs_uhd
        self.merge_spectral_images = merge_spectral_images
        self.pipeline = PreprocessingPipeline(cs=self.cs, mult_brightfield=mult_brightfield,brightfield_weight=brightfield_weight, merge_spectral_images=merge_spectral_images, to_grey=to_grey, cams=cams, config_file=config_file)
        self.channel_dim=channel_dim
        self.spect_number = spect_number
        if channel_dim==-1:
            self.transpose_fn = partial(np.transpose,axes=[2,0,1])            
        elif channel_dim==0:
            self.transpose_fn = identity
        elif channel_dim==2:
            self.transpose_fn = partial(np.transpose,axes=[2,0,1])
        elif channel_dim==None:
            pass
        else:
            raise NotImplementedError

    def __call__(self, path):
        im = np.array(load_tiff(path)).astype(np.int64)
            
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
        if self.spect_number is not None: return ims[self.spect_number]
        return tuple(ret_im for ret_im in  ims)

class TiffBytesLoader():
    def __init__(self, mult_brightfield=True, brightfield_weight=0.08642071155873016, merge_spectral_images=False):
        super(TiffBytesLoader,self).__init__()

        self.illuminant_D65 = xyz_from_xy(0.3127, 0.3291)
        self.cs = cs_uhd
        self.merge_spectral_images = merge_spectral_images
        self.pipeline = PreprocessingPipeline(cs=self.cs, mult_brightfield=mult_brightfield,brightfield_weight=brightfield_weight, merge_spectral_images=merge_spectral_images)

    def forward(self, bytesarray):
        imageByte = io.BytesIO(bytearray(bytesarray))
        kf = tifff.TiffFile(imageByte).pages.keyframe
        im = np.array(kf).astype(np.int64)
        im = self.pipeline(im)
        return im

from tifffile import imread
def load_tiff(path):
    return imread(path).astype(np.double)
    
