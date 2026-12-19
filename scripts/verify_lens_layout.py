"""Offline manual lens controls and curved mask UI at simulated Qt scaling."""
import argparse,json,os
from pathlib import Path
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFontDatabase
from photocoach.app import MainWindow,configure_appearance
from photocoach.settings import SettingsStore
from photocoach.gradients import LinearGradient,RadialGradient,RenderGeometry,OverlaySpec,overlay_pixels
from photocoach.coach import CoachFeedback


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--radial',action='store_true',default=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    app=QApplication([])
    for font in ('segoeui.ttf','msyh.ttc'):QFontDatabase.addApplicationFont('C:/Windows/Fonts/'+font)
    configure_appearance(app)
    w=MainWindow(settings_store=SettingsStore(args.output/'unused.json'))
    w.request_preview=lambda **kwargs:None;w.request_detail=lambda:None
    w.network_pool.start=lambda *args:(_ for _ in ()).throw(AssertionError('No network allowed'))
    w.store.activate(Path('Synthetic gradient layout.ARW'),'layout')
    w._set_controls(True);w._sync_controls();w.show()
    pixels=np.empty((600,900,3),np.uint8)
    pixels[:]=np.linspace(0,255,900,dtype=np.uint8)[None,:,None]
    pixels[200:400,200:650,1]=100
    w.preview.configure_photo((6000,4000));w.preview.display(pixels)
    items=tuple((RadialGradient if args.radial and i%2==0 else LinearGradient)(f'g{i}',('Foreground light with a long name' if i==0 else f'Gradient {i+1}'),
                (.1,.2+i*.1),(.85,.8),exposure_ev=.4,highlights=-.2) for i in range(4))
    from photocoach.lens import LensCorrections
    report=[]
    for size in ((1280,800),(1920,1080)):
        w.resize(*size);w.lens_section.set_expanded(True)
        for mode in ('neutral','corrected','mask','coach'):
            w.store.set_parameter('local_gradients',items)
            lens=LensCorrections() if mode=='neutral' else LensCorrections(-75,.6)
            w.store.set_parameter('lens_corrections',lens)
            w.preview.set_composition(w.store.current.composition,distortion=lens.distortion)
            w._sync_controls();w.coach_collapse.setChecked(mode!='coach')
            w.preview.display(pixels)
            w.local_gradients.edit_on_photo.setChecked(mode=='mask')
            w.local_gradients.show_mask.setChecked(mode=='mask');w.clipping.setChecked(mode=='clipping')
            if mode in ('mask','clipping'):
                w.preview.accept_overlay((overlay_pixels(pixels,RenderGeometry.full((6000,4000),w.store.current.composition,(900,600),lens.distortion),
                    OverlaySpec('mask',items[0]) if mode=='mask' else OverlaySpec('clipping')),(0,0,6000,4000)))
            if mode=='coach':
                state=w.store.current
                w.coach_text.show_feedback(CoachFeedback(state.photo_id,state.session_id,state.revision,
                    'Synthetic layout, no model request.','Local exposure adds by position.',
                    f'Try a small exposure change in local gradient {items[0].name}.',
                    'Stop if texture loses depth.',(),source='SIMULATED · Layout only',
                    answer='Use the gradient to balance the foreground. '*15))
            for _ in range(6):app.processEvents()
            w.edit_scroll.ensureWidgetVisible(w.lens_editor)
            for _ in range(3):app.processEvents()
            name=f'{size[0]}x{size[1]}-{mode}.png';assert w.grab().save(str(args.output/name))
            assert w.size().width()==size[0] and w.size().height()==size[1]
            for button in (w.lens_editor.reset,w.clipping):
                assert button.isVisible() and button.width()>=button.minimumSizeHint().width()
            for control in (*w.lens_editor.sliders.values(),w.lens_editor.reset):
                w.edit_scroll.ensureWidgetVisible(control);app.processEvents()
                viewport=w.edit_scroll.viewport()
                assert viewport.rect().contains(control.mapTo(viewport,control.rect().center()))
            assert w.preview.width()>=400 and w.preview.height()>=260
            report.append(dict(window=size,dpr=w.devicePixelRatioF(),mode=mode,screenshot=name,
                               photo_area=(w.preview.width(),w.preview.height())))
    assert w.api_budget.attempts==w.coach.calls==0
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    w._close_approved=True;w.close();print(json.dumps(report))


if __name__=='__main__':main()
