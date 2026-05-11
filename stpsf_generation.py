import stpsf

nrc = stpsf.NIRCam()
nrc.filter =  'F444W'
nrc.options['parity'] = 'even'
nrc.pixelscale = .03 # 30mas
psf = nrc.calc_psf( fov_arcsec = 4.98)     
# returns an astropy.io.fits.HDUlist containing PSF and header

datadir = '/Users/brownscholar/Desktop/Education/College Course Work/Fourth Year/Thesis/Research/Coding/Data/'
psf.writeto(datadir + 'generated_psf_4.98as.fits',overwrite = True)