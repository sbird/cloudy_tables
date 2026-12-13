# -*- coding: utf-8 -*-
"""Test the accuracy of the interpolation onto the cloudy grid"""
from __future__ import print_function
import os
import os.path as path
import subprocess
import numpy as np
import convert_cloudy as cc

#Test cases
class TestCase(object):
    """Test-case class, containing an exactly worked out table"""
    #Stop pytest trying to collect this as a test class
    __test__ = False

    def __init__(self, dens, temp, met = -1, redshift=3):
        self.dens = dens
        self.temp = temp
        self.met = met
        self.redshift = redshift
        self.species = ("H", "He", "C", "N", "O", "Ne", "Mg", "Si", "Fe")

    def make_table(self, atten, tdir="ion_out"):
        """Make the test cases"""
        #Imported here because it needs fake_spectra, which is not needed to test the interpolation.
        import make_cloudy_input as mc
        ooutdir = mc.output_cloudy_config(self.redshift, self.dens, self.met, self.temp, atten=atten, tdir=path.join(tdir,"test"))
        cloudy_exe = path.join(os.getcwd(),"cloudy.exe")
        if not path.exists(path.join(ooutdir, "ionization.dat")):
            subprocess.call([cloudy_exe, '-r', "cloudy_param"],cwd=ooutdir)
        self.table = cc.convert_single_file(path.join(ooutdir, "ionization.dat"))

    def get_ion(self, element, ionn):
        """Get the ion fraction direct from the file, using the same format as convert_cloudy uses"""
        cspe = self.species.index(element)
        return 10**self.table[cspe, ionn-1]

def do_tests(tests, atten=True,cdir="ion_out"):
    """Run test cases through cloudy explicitly and compare to results from the grid"""
    clou = cc.CloudyTable(3, cdir)
    ions = {"H":1, "Si":2, "C":4, "O":6, "He":1}
    maxd = 0.
    maxad = 0.
    for test in tests:
        print("== d = ",test.dens, "T=",np.round(10**test.temp,2),"==")
        test.make_table(atten, tdir=cdir)
        for (elem, ion) in ions.items():
            iotab = np.round(np.log10(clou.ion(elem, ion, 10**test.dens, 10**test.temp))[0],2)
            abstab = np.log10(test.get_ion(elem, ion))
            #Find percent deviation in log space
            if abstab < 0:
                dev = np.abs(iotab/abstab-1)
            elif iotab < 0:
                dev = np.abs(abstab/iotab -1)
            else:
                dev = 0.
            absdev = np.abs(iotab-abstab)
            maxd = np.max([maxd,dev])
            maxad = np.max([absdev,maxad])
            print(elem, ion, "ion=",abstab, iotab,"rel dev: ",np.round(dev,2), "abs dev: ",absdev)

    print("Max dev: ",maxd, "max abs dev: ",maxad)

def testCloudyFractions():
    """Check that interpolating the cloudy table does not overshoot, which can make ion fractions larger than one."""
    rng = np.random.default_rng(1)
    for red in (2, 3, 5):
        table = cc.CloudyTable(red)
        dens = rng.uniform(table.dens[0], table.dens[-1], 20000)
        temp = rng.uniform(table.temp[0], table.temp[-1], 20000)
        #The grid cell each point is in
        (dd, tt) = (np.searchsorted(table.dens, dens) - 1, np.searchsorted(table.temp, temp) - 1)
        for (elem, ion) in (("H", 1), ("C", 4), ("O", 6), ("Ne", 8), ("Mg", 10), ("Si", 4), ("Fe", 2)):
            grid = table.red_table[:, :, table.species.index(elem), ion-1]
            corners = np.array([grid[dd+ii, tt+jj] for ii in (0, 1) for jj in (0, 1)])
            #ion converts from gas density to hydrogen density.
            frac = np.log10(table.ion(elem, ion, 10**dens/0.774132, 10**temp))
            assert np.all(frac <= 1e-6)
            assert np.all(frac <= np.max(corners, axis=0) + 1e-6)
            assert np.all(frac >= np.min(corners, axis=0) - 1e-6)
            #Grid points should be reproduced
            (gd, gt) = np.meshgrid(table.dens, table.temp, indexing='ij')
            exact = table.ion(elem, ion, 10**gd.ravel()/0.774132, 10**gt.ravel())
            np.testing.assert_allclose(exact, 10**grid.ravel(), rtol=1e-6, atol=1e-12)

if __name__ == "__main__":
    testcases = [TestCase(-1.035,4.43), TestCase(-1.035, 4.4), TestCase(-2.43,5.77), TestCase(1.64,4.12), TestCase(0.52, 4.22), TestCase(-1.43, 4.26)]
    #print "==Uniform UVB attenuation=="
    #do_tests(testcases,1)
    print("==No UVB attenuation==")
    do_tests(testcases, False, "ion_out_no_atten")
    print("==Fancy UVB attenuation around Lya==")
    do_tests(testcases, True, "ion_out_photo_atten")
