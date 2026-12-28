import unittest
import numpy as np
from engine import normalize, read_image
from PIL import Image
from io import BytesIO

class Tests(unittest.TestCase):
    def test_normalize(self):
        np.testing.assert_allclose(normalize([[3,4]]), [[.6,.8]])
    def test_zero(self):
        self.assertTrue(np.isfinite(normalize([[0,0]])).all())
    def test_image(self):
        b = BytesIO()
        Image.new('RGB',(4,4)).save(b,format='PNG')
        self.assertEqual(read_image(b.getvalue()).size,(4,4))
    def test_invalid(self):
        with self.assertRaises(OSError):
            read_image(b'not an image')

if __name__ == '__main__':
    unittest.main()
