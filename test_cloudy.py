# -*- coding: utf-8 -*-
"""Test the accuracy of the interpolation onto the cloudy grid"""
from __future__ import print_function
import os
import os.path as path
import re
import subprocess
import numpy as np
import pytest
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
            #The test cases have hydrogen density, but ion takes gas density.
            iotab = np.round(np.log10(clou.ion(elem, ion, 10**test.dens/cc.hy_mass, 10**test.temp))[0],2)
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
            frac = np.log10(table.ion(elem, ion, 10**dens/cc.hy_mass, 10**temp))
            assert np.all(frac <= 1e-6)
            assert np.all(frac <= np.max(corners, axis=0) + 1e-6)
            assert np.all(frac >= np.min(corners, axis=0) - 1e-6)
            #Grid points should be reproduced
            (gd, gt) = np.meshgrid(table.dens, table.temp, indexing='ij')
            exact = table.ion(elem, ion, 10**gd.ravel()/cc.hy_mass, 10**gt.ravel())
            np.testing.assert_allclose(exact, 10**grid.ravel(), rtol=1e-6, atol=1e-12)

def testDensityConvention():
    """Check that ion takes gas density, rho / m_p, and does not change its arguments."""
    table = cc.CloudyTable(3)
    #A grid point with a hydrogen density of 10^-3 and a temperature of 10^4.5
    (dd, tt) = (20, 30)
    rho = np.array([1e-3/0.76, 1e-3/0.76])
    temp = np.array([10**4.5, 10**4.5])
    (rho_in, temp_in) = (rho.copy(), temp.copy())
    for _ in range(2):
        np.testing.assert_allclose(table.ion("C", 4, rho, temp), 10**table.red_table[dd, tt, 2, 3])
    np.testing.assert_array_equal(rho, rho_in)
    np.testing.assert_array_equal(temp, temp_in)
    #Integers should work
    np.testing.assert_allclose(table.ion("H", 1, np.array([1, 2]), np.array([10000, 10000])),
                               table.ion("H", 1, np.array([1., 2.]), np.array([1e4, 1e4])))

def testGetSolar():
    """Check that there is a solar abundance for each species."""
    table = cc.CloudyTable(3)
    assert table.get_solar("H") == 1
    assert table.get_solar("O") == 4.9e-4
    assert all(0 < table.get_solar(species) <= 1 for species in table.species)

@pytest.mark.parametrize("red", [0, 3, 7])
def testAttenuatedRate(red):
    """Check the HI photoionisation rate in the attenuated UVB given to cloudy."""
    pytest.importorskip("fake_spectra")
    import make_cloudy_input as mc
    uvb_path = path.join(path.dirname(path.abspath(__file__)), "UVB_tables")
    UVB = mc.UVBAtten(red, None)
    unatten = mc.load_uvb_table(red, uvb_path)
    def table_from_text(text):
        """Read the UVB back from the cloudy input"""
        pairs = re.findall(r"continue \(\s*(\S+)\s*,\s*(\S+)\s*\)", text)
        #Remove the points which set the background to zero: one at the start and two at the end
        return np.array([[float(xx) for xx in pair] for pair in pairs[1:-2]])
    for hden in (-7, -3, -2, -1.6, 0, 3.8):
        for temp in (3, 4, 8.55):
            rahmati = UVB.atten(hden, temp)
            for match_rate in (True, False):
                text = mc.gen_cloudy_uvb_shape_atten(unatten, red, hden, temp, match_rate=match_rate)
                table = table_from_text(text)
                assert np.shape(table) == np.shape(unatten)
                #Not changed below 13.6 eV, and only ever reduced
                low = unatten[:,0] < 0.999
                np.testing.assert_allclose(table[low], unatten[low])
                assert np.all(table[:,1] <= unatten[:,1] + 1e-9)
                rate = mc.uvb_photo_rate(table)/mc.uvb_photo_rate(unatten)
                if match_rate:
                    np.testing.assert_allclose(rate, rahmati, rtol=1e-4)
                else:
                    #Matched at 13.6 eV instead
                    edge = np.argmin(np.abs(unatten[:,0]-1))
                    np.testing.assert_allclose(10**(table[edge,1]-unatten[edge,1]), rahmati, rtol=1e-6)
                    assert rate >= rahmati*(1-1e-6)

def testHandleSingleLine():
    """Check that columns which cloudy did not separate with a space are split correctly."""
    cases = [("-1.000 -2.500", [-1, -2.5]),
             ("-30.000-0.500", [-30, -0.5]),
             ("-1.000-2.000-30.000", [-1, -2, -30]),
             #A fraction of one has no minus sign, and should not be lost
             ("0.000-30.000", [0, -30]),
             ("-7.492  0.000-30.000", [-7.492, 0, -30]),
             ("0.000-10.328-30.000", [0, -10.328, -30]),
             ("-7.438 -0.000-30.000", [-7.438, 0, -30])]
    for (line, expected) in cases:
        assert cc.handle_single_line(line.split()) == expected
    #Text is left alone
    assert cc.handle_single_line(["-1.000", "(H2)"]) == [-1, "(H2)"]

def testConvertSingleFile(tmp_path):
    """Check that a file containing joined columns is parsed into the right ions."""
    rows = {"Hydrogen": " -7.492  0.000-30.000 (H2)", "Helium": "-10.500 -5.000  0.000", "Carbon": "  0.000 -5.000",
            "Nitrogen": "  0.000-10.328", "Oxygen": "  0.000 -5.000", "Neon": "  0.000 -5.000",
            "Magnesium": "  0.000 -5.000", "Silicon": "  0.000 -5.000", "Iron": "-30.000"*16+"  0.000"}
    ionfile = tmp_path / "ionization.dat"
    ionfile.write_text("".join(" "+name.ljust(9)+row+"\n" for (name, row) in rows.items()))
    table = cc.convert_single_file(str(ionfile))
    assert table.shape == (9, cc.nions)
    expected = -30*np.ones_like(table)
    expected[:, :2] = [0, -5]
    expected[0, :2] = [-7.492, 0]
    expected[1, :3] = [-10.5, -5, 0]
    expected[3, :2] = [0, -10.328]
    expected[8, :] = [-30]*16 + [0]
    np.testing.assert_allclose(table, expected)

def testGridDir():
    """Check that floating point roundoff does not get into the directory names."""
    assert cc.grid_dir(-7, np.arange(3, 8.6, 0.05)[2]) == path.join("h-7.0", "T3.1")
    #This is the grid point at zero density, which is not quite zero.
    assert cc.grid_dir(np.arange(-7, 4, 0.2)[35], 4.45) == path.join("h0.0", "T4.45")

def testReadRedshifts(tmp_path):
    """Check that redshifts are found from the directory names."""
    for red in (3, 0, 2):
        (tmp_path / ("zz"+str(red))).mkdir()
    assert list(cc.read_redshifts(str(tmp_path))) == [0, 2, 3]

def testNonIntegerRedshifts(tmp_path, monkeypatch):
    """Check that tables at non-integer redshifts are loaded, and remembered without the cloudy output."""
    for red in ("2", "2.5", "10"):
        (tmp_path / ("zz"+red)).mkdir()
    assert list(cc.read_redshifts(str(tmp_path))) == [10, 2, 2.5]
    #Make a table where each entry is the negative redshift, in the order of the directories.
    def fake_tables(dens, temp, directory):
        reds = cc.read_redshifts(directory)
        return -reds[:, None, None, None, None]*np.ones((1, np.size(dens), np.size(temp), 9, cc.nions))
    monkeypatch.setattr(cc, "read_all_tables", fake_tables)
    for red in (2, 2.25, 2.5, 4, 10):
        np.testing.assert_allclose(cc.CloudyTable(red, str(tmp_path)).red_table, -red)
    #Now there is only the saved file
    for red in ("2", "2.5", "10"):
        (tmp_path / ("zz"+red)).rmdir()
    table = cc.CloudyTable(2.25, str(tmp_path))
    np.testing.assert_allclose(table.red_table, -2.25)
    assert table.get_red_bounds() == (2, 10)

def testRedshiftInterpolation():
    """Check interpolation in redshift just above z=4, and at the edges of the table."""
    table = cc.CloudyTable(4.05)
    np.testing.assert_allclose(table.red_table, 0.95*table.table[4] + 0.05*table.table[5], atol=1e-10)
    #Roundoff outside the table is allowed, but nothing larger.
    np.testing.assert_allclose(cc.CloudyTable(7.0001).red_table, table.table[7])
    with pytest.raises(ValueError):
        cc.CloudyTable(7.1)

if __name__ == "__main__":
    testcases = [TestCase(-1.035,4.43), TestCase(-1.035, 4.4), TestCase(-2.43,5.77), TestCase(1.64,4.12), TestCase(0.52, 4.22), TestCase(-1.43, 4.26)]
    #print "==Uniform UVB attenuation=="
    #do_tests(testcases,1)
    print("==No UVB attenuation==")
    do_tests(testcases, False, "ion_out_no_atten")
    print("==Fancy UVB attenuation around Lya==")
    do_tests(testcases, True, "ion_out_photo_atten")
