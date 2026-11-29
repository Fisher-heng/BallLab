import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
import numpy as np
from balllab.vision_api import VisionSettings, endpoint, parse_point, locate_ball


class VisionTests(unittest.TestCase):
    def point(self,**updates):
        data=dict(found=True,center=[50,80],bbox=[40,70,60,90],confidence=.9)
        data.update(updates)
        return json.dumps(data)

    def test_coordinate_mapping(self):
        p=parse_point(self.point(),(200,400),(100,200))
        self.assertEqual(p.center,(100,160))
        self.assertEqual(p.bbox,(80,140,40,40))

    def test_reject_invalid(self):
        for update in [dict(found=False),dict(center=[-1,0]),dict(center=[90,80]),dict(confidence=.1),dict(center=[True,80]),dict(bbox=[40,70,400,90]),dict(confidence=float('nan')),dict(found='true')]:
            with self.subTest(update=update),self.assertRaises(ValueError):
                parse_point(self.point(**update),(100,200),(100,200))

    def test_invalid_json(self):
        for content in ['explanation without JSON','[]','{"found":true}',None]:
            with self.assertRaises(ValueError):
                parse_point(content,(100,200),(100,200))

    def test_endpoint_validation(self):
        self.assertEqual(endpoint(VisionSettings(model='vision')), 'https://api.openai.com/v1/chat/completions')
        self.assertEqual(endpoint(VisionSettings(base_url='http://127.0.0.1:9999/v1',model='local')), 'http://127.0.0.1:9999/v1/chat/completions')
        for address in ['http://example.com/v1','file:///foo','https://user:password@example.com','https://example.com?key=x']:
            with self.assertRaises(ValueError):
                endpoint(VisionSettings(base_url=address,model='v'))
        with self.assertRaises(ValueError):
            endpoint(VisionSettings())
        for key in ['secret\nheader','密钥']:
            with self.assertRaises(ValueError) as caught:
                endpoint(VisionSettings(model='v',api_key=key))
            self.assertNotIn(key,str(caught.exception))

    def test_mock_server_real_image_request(self):
        captured=[]
        content=self.point()
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*a): pass
            def do_POST(self):
                captured.append((self.path,self.headers.get('Authorization'),json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                data=json.dumps({'choices':[{'message':{'content':content}}]}).encode()
                self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(data)
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            result=locate_ball(np.zeros((400,200,3),dtype=np.uint8),VisionSettings(base_url=f'http://127.0.0.1:{server.server_port}/v1',model='mock-vision',api_key='test-only',max_edge=400))
            self.assertEqual(result.center,(50,80))
            path,auth,body=captured[0]
            self.assertEqual(path,'/v1/chat/completions')
            self.assertEqual(auth,'Bearer test-only')
            self.assertEqual(body['model'],'mock-vision')
            self.assertTrue(body['messages'][0]['content'][1]['image_url']['url'].startswith('data:image/jpeg;base64,'))
            self.assertEqual(len(captured),1)
        finally:
            server.shutdown();server.server_close();thread.join(timeout=2)

    def test_http_error_redacts_provider_body(self):
        from urllib.error import HTTPError
        import io
        error=HTTPError('https://api.example.com',401,'Unauthorized',{},io.BytesIO(b'echo-secret-key'))
        with patch('urllib.request.OpenerDirector.open',side_effect=error):
            with self.assertRaises(ValueError) as caught:
                locate_ball(np.zeros((200,100,3),dtype=np.uint8),VisionSettings(model='v',api_key='echo-secret-key'))
            self.assertNotIn('echo-secret-key',str(caught.exception))

if __name__=='__main__': unittest.main()
