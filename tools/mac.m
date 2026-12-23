#import <AppKit/AppKit.h>
#import <PDFKit/PDFKit.h>
#include "mac.h"

static NSData *png(NSData *tiff) {
    return [[NSBitmapImageRep imageRepWithData:tiff] representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
}
int pdf_blocks(const void *data, size_t n, int from, int to, int see, sb *o) {
    @autoreleasepool {
        PDFDocument *d = [[[PDFDocument alloc] initWithData:[NSData dataWithBytes:data length:n]] autorelease];
        int N = (int)d.pageCount;
        if (d.isLocked) return -1;
        if (!to || to > N) to = N;
        int few = to - from < 5;
        sb_puts(o, "[");
        for (int i = from; i <= to; i++) @autoreleasepool {
            PDFPage *p = [d pageAtIndex:i - 1];
            NSMutableString *all = [NSMutableString stringWithString:p.string ? p.string : @""];
            for (PDFAnnotation *a in p.annotations) {   // what is written in a form's fields and in notes is not in the page's text
                NSString *v = a.widgetStringValue.length ? a.widgetStringValue : a.contents;
                if (v.length && ![a.type isEqual:@"Popup"]) [all appendFormat:@"\n[%@: %@]", a.fieldName ? a.fieldName : a.type, v];
            }
            NSString *s = [all stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
            // 1400 pixels: 10 point text on an A4 page can still be read, for 900 (Inkling) to 1800 (Glimmer) tokens
            int scan = s.length < 40;
            NSData *pic = see && (few || scan) ? png([p thumbnailOfSize:NSMakeSize(1400, 1400) forBox:kPDFDisplayBoxCropBox].TIFFRepresentation) : nil;
            NSData *t = [[NSString stringWithFormat:@"%@Page %d of %d%s:\n%@", i > from ? @"\n" : @"", i, N,
                          pic ? ", also shown as a picture" : scan ? " (hardly any text: a scan or a drawing, which cannot be shown)" : "", s]
                         dataUsingEncoding:NSUTF8StringEncoding];
            sb_puts(o, i > from ? ", {\"type\": \"text\", \"text\": " : "{\"type\": \"text\", \"text\": ");
            jw_str(o, t.bytes, t.length); sb_puts(o, "}");
            if (pic) sb_printf(o, ", {\"type\": \"image\", \"source\": {\"type\": \"base64\", \"media_type\": \"image/png\", \"data\": \"%s\"}}",
                               [pic base64EncodedStringWithOptions:0].UTF8String);
        }
        sb_puts(o, "]");
        return N;
    }
}
void pdf_sample(const char *path) {
    @autoreleasepool {
        CGRect a4 = { { 0, 0 }, { 595, 842 } };
        CGContextRef c = CGPDFContextCreateWithURL((CFURLRef)[NSURL fileURLWithPath:@(path)], &a4, NULL);
        NSGraphicsContext.currentContext = [NSGraphicsContext graphicsContextWithCGContext:c flipped:NO];
        for (int i = 1; i <= 7; i++) {
            CGPDFContextBeginPage(c, NULL);
            if (i < 7) [[NSString stringWithFormat:@"This is enough text for a page that is no scan: w%d", i] drawAtPoint:NSMakePoint(72, 700) withAttributes:nil];
            else CGContextSetRGBFillColor(c, 1, 0, 0, 1), CGContextFillRect(c, CGRectMake(100, 100, 300, 300));
            CGPDFContextEndPage(c);
        }
        CGPDFContextClose(c); CGContextRelease(c);
    }
}
