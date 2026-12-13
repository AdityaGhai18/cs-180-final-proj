"""Exercise the recording endpoint without opening a camera or loading models."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from server import save_video


class RecordingTest(unittest.IsolatedAsyncioTestCase):
    async def test_save_and_reject_cross_origin(self):
        with TemporaryDirectory() as root:
            (Path(root) / 'Desktop').mkdir()
            app = web.Application()
            app.router.add_post('/recording', save_video)
            async with TestClient(TestServer(app)) as client:
                origin = str(client.make_url('/')).rstrip('/')
                with patch.object(Path, 'home', return_value=Path(root)):
                    result = await client.post('/recording', data=b'video-data',
                                               headers={'Origin': origin, 'Content-Type': 'video/webm'})
                    self.assertEqual(result.status, 200)
                    name = (await result.json())['filename']
                    self.assertEqual((Path(root) / 'Desktop' / name).read_bytes(), b'video-data')
                    rejected = await client.post('/recording', data=b'x',
                                                 headers={'Origin': 'http://example.com',
                                                          'Content-Type': 'video/webm'})
                    self.assertEqual(rejected.status, 403)


if __name__ == '__main__':
    unittest.main()
